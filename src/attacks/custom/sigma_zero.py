"""Sigma-Zero L0 attack: clean implementation with restarts and targeted support."""
from __future__ import annotations

from typing import Optional, Union

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from adv_lib.utils.losses import difference_of_logits
from torch import Tensor, nn


def _normalize_grad(grad: Tensor, mode: Union[str, float]) -> Tensor:
    """Normalize gradients based on the specified norm."""
    if isinstance(mode, str):
        if mode == "sign":
            return grad.sign()
        try:
            mode = float(mode)
        except ValueError:
            mode = float("inf")

    flat_grad = grad.flatten(1)
    if mode == float("inf"):
        norms = flat_grad.abs().amax(dim=1, keepdim=True)
    else:
        norms = flat_grad.norm(p=mode, dim=1, keepdim=True)
    
    norms.clamp_(min=1e-12)
    return (flat_grad / norms).view_as(grad)


def _prepare_warm_start(
    model: nn.Module, inputs: Tensor, labels: Tensor, delta: Tensor, targeted: bool
) -> None:
    """Keep warm start perturbation only if it is already adversarial."""
    with torch.no_grad():
        adv = (inputs + delta).clamp(0, 1)
        preds = model(adv).argmax(dim=1)
        is_adv = preds == labels if targeted else preds != labels
    delta.data[~is_adv] = 0


def sigma_zero(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    steps: int = 100,
    lr: float = 1.0,
    sigma: float = 1e-3,
    threshold: float = 0.3,
    epsilon_budget: Optional[float] = None,
    grad_norm: Union[str, float] = float("inf"),
    t: float = 0.01,
    targeted: bool = False,
    targets: Optional[Tensor] = None,
    random_init: bool = False,
    random_init_scale: float = 0.1,
    starting_points: Optional[Tensor] = None,
    verbose: bool = False,
    **kwargs
) -> Tensor:
    """
    Sigma-Zero L0 attack implementation.
    
    Args:
        model: Model to attack
        inputs: Input images
        labels: Original labels (for untargeted) or target labels (if targets=None and targeted=True)
        steps: Number of optimization steps
        lr: Learning rate
        sigma: Noise scale for gradient estimation
        threshold: Threshold for L0 perturbation
        epsilon_budget: Maximum perturbation budget
        grad_norm: Norm for gradient normalization
        t: Temperature for softmax
        targeted: If True, run targeted attack
        targets: Target classes for targeted attack. If None and targeted=True, uses labels as targets
        random_init: Whether to use random initialization
        random_init_scale: Scale for random initialization
        starting_points: Starting points for optimization
        verbose: Whether to print verbose output
    """
    device, dtype = inputs.device, inputs.dtype
    batch_size = len(inputs)
    max_size = inputs[0].numel()
    
    # For targeted attacks, use targets if provided
    attack_targets = targets if (targeted and targets is not None) else labels

    # Initialization
    delta = torch.zeros_like(inputs, requires_grad=True)
    
    if starting_points is not None:
        delta.data.copy_(starting_points.to(device) - inputs)
        _prepare_warm_start(model, inputs, attack_targets, delta, targeted)
    elif random_init:
        delta.data.uniform_(-1.0, 1.0).mul_(random_init_scale)
        delta.data.add_(inputs).clamp_(0, 1).sub_(inputs)

    optimizer = optim.Adam([delta], lr=lr)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr / 10)

    # Tracking best results
    best_delta = delta.detach().clone()
    best_l0 = torch.full((batch_size,), float(max_size), device=device, dtype=dtype)
    
    if starting_points is not None or random_init:
        curr_l0 = delta.detach().flatten(1).ne(0).sum(dim=1).to(dtype)
        best_l0 = torch.where(curr_l0 > 0, curr_l0, best_l0)

    query_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    th = torch.full_like(inputs, threshold)

    for _ in range(steps):
        if not query_mask.any():
            break

        optimizer.zero_grad()
        
        # Working on active samples only
        active_delta = delta[query_mask].clone().detach().requires_grad_(True)
        active_inputs = inputs[query_mask]
        active_labels = attack_targets[query_mask]
        
        logits = model(active_inputs + active_delta)
        
        # Loss computation
        if targeted:
            dl_loss = (-difference_of_logits(logits, active_labels)).clamp(min=0)
        else:
            dl_loss = difference_of_logits(logits, active_labels).clamp(min=0)

        flat_delta = active_delta.flatten(1)
        l0_approx = flat_delta.square().div(flat_delta.square().add(sigma)).sum(dim=1)
        l0_normalized = l0_approx / flat_delta.shape[1]
        
        loss = (dl_loss + l0_normalized).mean()
        loss.backward()

        # Gradient update
        if delta.grad is None:
            delta.grad = torch.zeros_like(delta)
        delta.grad[query_mask] = _normalize_grad(active_delta.grad, grad_norm)
        
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            # Project to box constraints
            delta.data.add_(inputs).clamp_(0, 1).sub_(inputs)
            
            # Update threshold
            preds = logits.argmax(1)
            is_adv_step = preds == active_labels if targeted else preds != active_labels
            
            # Update best results
            true_l0 = flat_delta.ne(0).sum(dim=1).to(dtype)
            improved = is_adv_step & (true_l0 < best_l0[query_mask])
            
            if improved.any():
                # Map improved back to full batch size indices
                active_indices = torch.where(query_mask)[0]
                improved_indices = active_indices[improved]
                
                best_l0[improved_indices] = true_l0[improved]
                best_delta[improved_indices] = active_delta[improved].detach()

            # Dynamic threshold adjustment
            lr_curr = scheduler.get_last_lr()[0]
            th_active = th[query_mask]
            adjustment = t * lr_curr
            
            th_active[is_adv_step] += adjustment
            th_active[~is_adv_step] -= adjustment
            th[query_mask] = th_active.clamp(0, 1)
            
            # Hard thresholding
            delta.data[delta.data.abs() < th] = 0
            
            # Check budget
            if epsilon_budget is not None:
                query_mask[best_l0 <= epsilon_budget] = False

    return inputs + best_delta


def get_attack(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    steps: int = 100,
    targeted: bool = False,
    targets: Optional[Tensor] = None,
    **kwargs
) -> Tensor:
    """
    Thin wrapper for Sigma-Zero attack.
    
    The evaluator handles restarts externally by calling this function multiple times.
    The evaluator handles targeting externally by calling with appropriate targets.
    """
    # For targeted attacks, use targets if provided
    attack_targets = targets if (targeted and targets is not None) else labels
    
    adv = sigma_zero(
        model=model,
        inputs=inputs,
        labels=labels,
        targets=attack_targets,
        steps=steps,
        targeted=targeted,
        **kwargs
    )
    
    if targeted:
        return adv, attack_targets
    
    return adv


def get_attack_star(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    steps: int = 100,
    targeted: bool = False,
    targets: Optional[Tensor] = None,
    **kwargs
) -> Tensor:
    """
    Sigma-Zero Star: Special parameterization with sigma=1.0 and threshold=0.1.
    """
    kwargs['sigma'] = 1.0
    kwargs['threshold'] = 0.1
    return get_attack(
        model=model,
        inputs=inputs,
        labels=labels,
        steps=steps,
        targeted=targeted,
        targets=targets,
        **kwargs
    )
