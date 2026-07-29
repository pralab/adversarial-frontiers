"""
APGD-based minimum-norm attack.
"""

import math
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adv_lib.utils.losses import difference_of_logits, difference_of_logits_ratio


from utils.init_utils import initialize_perturbation, project_l1_delta, _batch_view, delta_norm as compute_delta_norm





def check_oscillation(loss_steps: Tensor, j: int, k: int, k3: float = 0.75) -> Tensor:
    t = torch.zeros_like(loss_steps[0])
    for idx in range(k):
        t.add_(loss_steps[j - idx] > loss_steps[j - idx - 1])
    return t <= k * k3


def _prepare_eps(eps: Union[float, Tensor], batch_size: int, device: torch.device) -> Tensor:
    if isinstance(eps, (int, float)):
        return torch.full((batch_size,), float(eps), device=device)
    eps_tensor = torch.as_tensor(eps, device=device, dtype=torch.float)
    if eps_tensor.ndim == 0:
        return eps_tensor.expand(batch_size)
    if eps_tensor.shape != (batch_size,):
        raise ValueError(f"eps_init shape {eps_tensor.shape} incompatible with batch size {batch_size}")
    return eps_tensor


def _project_to_ball(inputs: Tensor,
                     adv: Tensor,
                     eps: Tensor,
                     norm: float) -> Tensor:
    batch_size = adv.size(0)
    view = lambda tensor: tensor.view(batch_size, *([1] * (inputs.ndim - 1)))
    delta = adv - inputs

    if norm == float('inf'):
        eps_view = view(eps)
        delta = delta.clamp_(min=-eps_view, max=eps_view)

    elif norm == 2:
        flat = delta.flatten(1)
        norms = flat.norm(p=2, dim=1, keepdim=True).clamp_(min=1e-12)
        scale = torch.min(torch.ones_like(norms), eps.view(-1, 1) / norms)
        flat.mul_(scale)
        delta = flat.view_as(delta)

    elif norm == 1:
        delta = project_l1_delta(inputs, delta, eps)

    else:
        raise ValueError(f"Unsupported norm {norm}")

    return (inputs + delta).clamp_(0, 1)


def _binary_search_warm_start(model: nn.Module,
                              inputs: Tensor,
                              x_init: Tensor,
                              labels: Tensor,
                              norm: float,
                              targeted: bool,
                              steps: int) -> Tensor:
    if steps <= 0:
        return x_init.clone()

    masked_view = lambda tensor: tensor.view(-1, *([1] * (inputs.ndim - 1)))

    with torch.no_grad():
        refined = x_init.clone()
        preds = model(refined).argmax(dim=1)
        is_adv = (preds == labels) if targeted else (preds != labels)

        if not is_adv.any():
            return refined

        lower = torch.zeros_like(is_adv, dtype=inputs.dtype)
        upper = torch.ones_like(is_adv, dtype=inputs.dtype)
        diff = refined - inputs

        mask = is_adv
        base_inputs = inputs[mask]
        base_diff = diff[mask]
        lower_mask = lower[mask]
        upper_mask = upper[mask]

        for _ in range(steps):
            if lower_mask.numel() == 0:
                break
            mid_mask = (lower_mask + upper_mask) / 2
            mid_points = base_inputs + base_diff * masked_view(mid_mask)
            mid_points = mid_points.clamp_(min=0, max=1)
            
            logits_mid = model(mid_points)
            preds_mid = logits_mid.argmax(dim=1)
            labels_mid = labels[mask]
            is_adv_mid = (preds_mid == labels_mid) if targeted else (preds_mid != labels_mid)

            lower_mask = torch.where(is_adv_mid, lower_mask, mid_mask)
            upper_mask = torch.where(is_adv_mid, mid_mask, upper_mask)

        if upper_mask.numel() > 0:
            refined_mask = base_inputs + base_diff * masked_view(upper_mask)
            refined[mask] = refined_mask.clamp_(min=0, max=1)

    return refined


def _apgd_min_loop(model: nn.Module,
                   inputs: Tensor,
                   labels: Tensor,
                   eps_init: Tensor,
                   norm: float,
                   targeted: bool,
                   n_iter: int,
                   loss_function: str,
                   eot_iter: int,
                   rho: float,
                   alpha: Optional[float],
                   gamma_init: float,
                   gamma_final: float,
                   x_init: Optional[Tensor] = None,
                   search_steps: int = 10,
                   debug: bool = False,
                   *,
                   random_init: bool = False,
                   scheduler_period: Optional[int] = None) -> Tuple[Tensor, Tensor]:
    
    if loss_function.lower() == 'ce':
        def criterion_indiv(lo, la):
            ce = F.cross_entropy(lo, la, reduction='none')
            return -ce if targeted else ce
    elif loss_function.lower() == 'dl':
        def criterion_indiv(lo, la):
            dl = difference_of_logits(lo, la)
            return dl if targeted else -dl
    elif loss_function.lower() == 'dlr':
        def criterion_indiv(lo, la):
            dlr_val = difference_of_logits_ratio(lo, la, targeted=targeted)
            return dlr_val if targeted else -dlr_val
    else:
        raise ValueError(f"Unsupported loss {loss_function}. Use 'ce', 'dl', or 'dlr'.")

    device = inputs.device
    batch_size = inputs.shape[0]
    batch_view = lambda tensor: _batch_view(tensor, inputs.ndim)

    dual_map = {1: float('inf'), 2: 2, float('inf'): 1}
    dual = dual_map[norm]

    worst_norm = torch.maximum(inputs, 1 - inputs).flatten(1).norm(p=norm, dim=1)
    base_default = {float('inf'): 8/255, 2: 0.5, 1: 12.0}.get(norm, 0.5)

    eps = eps_init.clone()
    if not torch.isfinite(eps).all():
        default_tensor = torch.full((batch_size,), float(base_default), device=device, dtype=eps.dtype)
        eps = torch.where(torch.isfinite(eps), eps, default_tensor)

    eps = torch.minimum(eps, worst_norm).clamp_min(1e-12)

    best_norm = worst_norm.clone()
    best_adv = inputs.clone()

    if x_init is not None:
        x_adv = _binary_search_warm_start(
            model=model, inputs=inputs, x_init=x_init, labels=labels,
            norm=norm, targeted=targeted, steps=search_steps
        )
        with torch.no_grad():
            delta_init = x_adv - inputs
            delta_norm_init = compute_delta_norm(delta_init, norm)
            preds_init = model(x_adv).argmax(dim=1)
            is_adv_init = (preds_init != labels) if not targeted else (preds_init == labels)

        eps = torch.where(is_adv_init, torch.minimum(eps, delta_norm_init + 1e-6), eps)
        eps = eps * (1.0 + 1e-6 * torch.rand_like(eps))
        eps = torch.minimum(eps, worst_norm)
        
        best_norm = torch.where(is_adv_init, delta_norm_init, best_norm)
        best_adv = torch.where(batch_view(is_adv_init), x_adv, best_adv)
        
    elif random_init:
        x_adv = initialize_perturbation(inputs, eps, norm)
    else:
        x_adv = inputs.clone()

    x_adv.clamp_(min=0, max=1)
    x_best = x_adv.clone()

    loss_steps = torch.zeros(n_iter, batch_size, device=device)
    loss_best_steps = torch.zeros(n_iter + 1, batch_size, device=device)
    adv_found_steps = torch.zeros_like(loss_best_steps)

    x_adv.requires_grad_()
    grad = torch.zeros_like(inputs)
    for _ in range(max(1, eot_iter)):
        logits = model(x_adv)
        loss_indiv = criterion_indiv(logits, labels)
        grad.add_(torch.autograd.grad(loss_indiv.sum(), x_adv, only_inputs=True)[0])

    grad.div_(max(1, eot_iter))
    grad_best = grad.clone()
    x_adv.detach_()
    logits = logits.detach()

    preds = logits.argmax(dim=1)
    adv_found = (preds == labels) if targeted else (preds != labels)
    adv_found_steps[0] = adv_found
    loss_best = loss_indiv.detach().clone()

    delta = x_adv - inputs
    delta_norm_val = compute_delta_norm(delta, norm)
    improved = adv_found & (delta_norm_val <= best_norm)
    best_adv = torch.where(batch_view(improved), x_adv, best_adv)
    best_norm = torch.where(adv_found, torch.minimum(best_norm, delta_norm_val), best_norm)


    alpha_base = float(alpha) if alpha is not None else (2 if norm in (2, float('inf')) else 1)
    step_size = alpha_base * eps
    x_adv_old = x_adv.clone()
    
    k = max(int(0.22 * n_iter), 1)
    n_iter_min = max(int(0.06 * n_iter), 1)
    size_decr = max(int(0.03 * n_iter), 1)
    counter3 = 0
    cosine_denom = max(n_iter - 1, 1)

    if norm == 1:
        k = max(int(0.04 * n_iter), 1)
        n_fts = inputs[0].numel()
        if x_init is None:
            topk = torch.ones(len(inputs), device=device).mul_(0.2)
            sp_old = torch.full_like(topk, n_fts, dtype=torch.float)
        else:
            sp_old = (x_adv - inputs).flatten(1).norm(p=0, dim=1)
            topk = sp_old / n_fts / 1.5
        adasp_redstep = 1.5
        adasp_minstep = 50.0

    loss_best_last_check = loss_best.clone()
    reduced_last_check = torch.zeros_like(loss_best, dtype=torch.bool)

    for i in range(n_iter):
        if scheduler_period is not None:
            # Cyclical/Restart Schedule
            # No 'min' clamp, allowing it to oscillate
            cosine = (1 + math.cos(math.pi * i / scheduler_period)) / 2
        else:
            # Original Decay Schedule (Clamps at end)
            cosine = (1 + math.cos(math.pi * min(i, cosine_denom) / cosine_denom)) / 2
            
        gamma = gamma_final + (gamma_init - gamma_final) * cosine

        if norm == float('inf'):
            lower = (inputs - batch_view(eps)).clamp_(min=0, max=1)
            upper = (inputs + batch_view(eps)).clamp_(min=0, max=1)

        grad2 = x_adv - x_adv_old
        x_adv_old = x_adv
        momentum = 0.75 if i else 1.0

        if norm == float('inf'):
            x_adv_1 = x_adv.addcmul(batch_view(step_size), torch.sign(grad))
            torch.minimum(torch.maximum(x_adv_1, lower, out=x_adv_1), upper, out=x_adv_1)
            x_adv_1.lerp_(x_adv, weight=1 - momentum).add_(grad2, alpha=1 - momentum)
            torch.minimum(torch.maximum(x_adv_1, lower, out=x_adv_1), upper, out=x_adv_1)

        elif norm == 2:
            norm_grad = grad.flatten(1).norm(p=2, dim=1).add_(1e-12)
            delta = x_adv.addcmul(grad, batch_view(step_size / norm_grad))
            delta.sub_(inputs)
            delta_norm = delta.flatten(1).norm(p=2, dim=1).add_(1e-12)
            scaled = torch.min(delta_norm, eps).div_(delta_norm)
            x_adv_1 = delta.mul_(batch_view(scaled)).add_(inputs).clamp_(min=0, max=1)

            delta = x_adv_1.lerp_(x_adv, weight=1 - momentum).add_(grad2, alpha=1 - momentum)
            delta.sub_(inputs)
            delta_norm = delta.flatten(1).norm(p=2, dim=1).add_(1e-12)
            scaled = torch.min(delta_norm, eps).div_(delta_norm)
            x_adv_1 = delta.mul_(batch_view(scaled)).add_(inputs).clamp_(min=0, max=1)

        elif norm == 1:
            grad_abs = grad.abs()
            grad_topk = grad_abs.flatten(1).sort(dim=1).values
            topk_curr = (1 - topk).mul_(n_fts).clamp_(min=0, max=n_fts - 1).long()
            grad_thresh = grad_topk.gather(1, topk_curr.unsqueeze(1))
            grad.mul_(grad_abs >= batch_view(grad_thresh))
            grad_sign = grad.sign()

            norm_l1 = grad_sign.flatten(1).norm(p=1, dim=1).add_(1e-10)
            x_adv.addcmul_(grad_sign, batch_view(step_size / norm_l1))
            delta_current = x_adv - inputs
            delta_projected = project_l1_delta(inputs, delta_current, eps)
            x_adv_1 = inputs + delta_projected
        else:
            raise ValueError(f"Unsupported norm {norm}")

        x_adv = x_adv_1
        x_adv.requires_grad_(True)
        grad.zero_()
        for _ in range(max(1, eot_iter)):
            logits = model(x_adv)
            loss_indiv = criterion_indiv(logits, labels)
            grad.add_(torch.autograd.grad(loss_indiv.sum(), x_adv, only_inputs=True)[0])

        grad.div_(max(1, eot_iter))
        x_adv.detach_()
        loss_indiv = loss_indiv.detach()

        preds = logits.argmax(dim=1)
        is_adv = (preds == labels) if targeted else (preds != labels)
        adv_found.logical_or_(is_adv)
        adv_found_steps[i + 1] = adv_found

        loss_steps[i] = loss_indiv
        better = loss_indiv > loss_best
        x_best[better] = x_adv[better]
        grad_best[better] = grad[better]
        loss_best[better] = loss_indiv[better]
        loss_best_steps[i + 1] = loss_best

        delta = x_adv - inputs
        delta_norm_val = compute_delta_norm(delta, norm)
        if debug:
            print(f"[apgd_min] iter={i:03d} med_eps={eps.median().item():.5f} med_norm={delta_norm_val.median().item():.5f}")
            
        first_adv = is_adv & ~adv_found_steps[i].bool()
        smaller = is_adv & (delta_norm_val < best_norm)
        update_mask = first_adv | smaller
        
        if update_mask.any():
            best_norm = torch.where(update_mask, delta_norm_val, best_norm)
            best_adv = torch.where(batch_view(update_mask), x_adv, best_adv)

        grad_detached = grad.detach()
        grad_dual = grad_detached.flatten(1).norm(p=dual, dim=1).clamp_(min=1e-12)
        dist_to_boundary = loss_indiv.abs() / grad_dual

        eps_old = eps.clone()
        eps = torch.where(
            is_adv,
            torch.minimum(eps * (1 - gamma), best_norm),
            torch.where(adv_found, eps * (1 + gamma), delta_norm_val + dist_to_boundary),
        )
        eps = torch.minimum(eps, worst_norm).clamp_(min=0)
        eps_ratio = torch.where(eps_old > 0, eps / eps_old, torch.ones_like(eps))
        step_size.mul_(eps_ratio)

        x_adv = _project_to_ball(inputs, x_adv, eps, norm)

        counter3 += 1
        if counter3 == k:
            if norm in (2, float('inf')):
                oscillating = check_oscillation(loss_steps, i, k, k3=rho)
                no_improvement = (~reduced_last_check) & (loss_best_last_check >= loss_best)
                reduced_last_check = oscillating | no_improvement
                loss_best_last_check = loss_best

                if reduced_last_check.any():
                    step_size[reduced_last_check] /= 2.0
                    x_adv[reduced_last_check] = x_best[reduced_last_check]
                    grad[reduced_last_check] = grad_best[reduced_last_check]

                k = max(k - size_decr, n_iter_min)

            elif norm == 1:
                ref_adv = torch.where(batch_view(adv_found), best_adv, x_best)
                sp_curr = (ref_adv - inputs).flatten(1).norm(p=0, dim=1)
                reduced_topk = (sp_curr / sp_old) < 0.95
                topk = sp_curr / n_fts / 1.5
                step_size = torch.where(reduced_topk, alpha_base * eps, step_size / adasp_redstep)
                step_size = torch.min(torch.max(step_size, alpha_base * eps / adasp_minstep), alpha_base * eps)
                sp_old = sp_curr

                x_adv[reduced_topk] = ref_adv[reduced_topk]
                grad[reduced_topk] = grad_best[reduced_topk]

            counter3 = 0

    return best_adv


def apgd_min(model: nn.Module,
             inputs: Tensor,
             labels: Tensor,
             norm: float,
             targeted: bool = False,
             targets: Optional[Tensor] = None,
             steps: int = 100,
             loss: str = 'dlr',
             eps_init: Optional[Union[float, Tensor]] = None,
             alpha: Optional[float] = None,
             rho: float = 0.75,
             eot_iter: int = 1,
             gamma_init: float = 0.05,
             gamma_final: float = 0.001,
             x_init: Optional[Tensor] = None,
             search_steps: int = 10,
             debug: bool = False,
             *,
             random_init: bool = False,
             scheduler_period: Optional[int] = None,
             **kwargs) -> Tensor:
    """
    APGD Min attack.
    
    Args:
        model: Model to attack
        inputs: Input images
        labels: Original labels (for untargeted) or target labels (if targets=None and targeted=True)
        norm: Norm to minimize (float('inf'), 2.0, or 1.0)
        targeted: If True, run targeted attack
        targets: Target classes for targeted attack. If None and targeted=True, uses labels as targets
        ...
    """
    if inputs.min() < 0 or inputs.max() > 1:
        raise ValueError('Inputs must be within [0, 1].')

    device = inputs.device
    batch_size = inputs.size(0)
    
    # For targeted attacks, use targets if provided
    attack_targets = targets if (targeted and targets is not None) else labels
    eps_tensor = _prepare_eps(eps_init if eps_init is not None else float('inf'), batch_size, device)

    adv = _apgd_min_loop(
        model=model, inputs=inputs, labels=attack_targets, eps_init=eps_tensor,
        norm=norm, targeted=targeted, n_iter=steps, loss_function=loss,
        eot_iter=eot_iter, rho=rho, alpha=float(alpha) if alpha is not None else None,
        gamma_init=gamma_init, gamma_final=gamma_final, x_init=x_init,
        search_steps=search_steps,
        debug=debug, random_init=random_init, scheduler_period=scheduler_period
    )
    return adv


def get_attack(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    norm: Union[float, str] = 2,
    targeted: bool = False,
    targets: Optional[Tensor] = None,
    steps: int = 100,
    **kwargs
) -> Tensor:
    """
    Thin wrapper for APGD Min attack.
    
    The evaluator handles restarts externally by calling this function multiple times.
    The evaluator handles targeting externally by calling with appropriate targets.
    """
    # Normalize norm
    if isinstance(norm, str):
        if norm.lower() == 'linf':
            norm = float('inf')
        elif norm.lower() == 'l2':
            norm = 2
        elif norm.lower() == 'l1':
            norm = 1
        else:
            norm = float(norm)

    # For targeted attacks, use targets if provided
    attack_targets = targets if (targeted and targets is not None) else labels
    
    if 'eps' in kwargs and 'eps_init' not in kwargs:
        kwargs['eps_init'] = kwargs.pop('eps')
    
    adv = apgd_min(
        model=model,
        inputs=inputs,
        labels=labels,
        norm=norm,
        targets=attack_targets,
        steps=steps,
        targeted=targeted,
        **kwargs
    )
    
    if targeted:
        return adv, attack_targets
    
    return adv


def get_attack_ce(*args, **kwargs):
    kwargs['loss'] = 'ce'
    return get_attack(*args, **kwargs)


def get_attack_dlr(*args, **kwargs):
    kwargs['loss'] = 'dlr'
    return get_attack(*args, **kwargs)


def get_attack_ce_ca100(*args, **kwargs):
    kwargs['loss'] = 'ce'
    kwargs['scheduler_period'] = 100
    kwargs.setdefault('steps', 100)
    return get_attack(*args, **kwargs)


def get_attack_dlr_ca100(*args, **kwargs):
    kwargs['loss'] = 'dlr'
    kwargs['scheduler_period'] = 100
    kwargs.setdefault('steps', 100)
    return get_attack(*args, **kwargs)
