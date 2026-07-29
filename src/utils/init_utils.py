import math
import torch
from torch import Tensor
from torch.nn import functional as F

def _batch_view(tensor: Tensor, ndim: int) -> Tensor:
    return tensor.view(-1, *([1] * (ndim - 1)))

def _l1_projection_box(inputs: Tensor, delta: Tensor, eps: Tensor) -> Tensor:
    """
    Project delta onto the L1 ball of radius eps, centered at inputs,
    while ensuring inputs + delta is within [0, 1].
    """
    device = inputs.device
    shape = inputs.shape
    inputs, delta = inputs.flatten(1), delta.flatten(1)
    upper = torch.min(1 - inputs - delta, inputs + delta).clamp_(max=0)
    lower = delta.abs().neg_()
    correction = upper.clone()

    values, indices = torch.sort(torch.cat((upper, lower), dim=1).neg_(), dim=1)
    shifted = F.pad(values[:, 1:], (0, 1))

    inequality = (indices < upper.shape[1]).float().mul_(2).sub_(1).cumsum_(dim=1)

    sum_upper = upper.sum(dim=1)
    rhs = lower.sum(dim=1).add_(eps)
    need_adjust = rhs < sum_upper
    scan = (shifted - values).mul_(inequality).cumsum_(dim=1).sub_(sum_upper.unsqueeze(-1))

    if need_adjust.any():
        lb = torch.zeros(need_adjust.sum(), device=device)
        ub = torch.full_like(lb, values.shape[1] - 1)
        nitermax = math.ceil(math.log2(values.shape[1]))
        counter = 0
        while counter < nitermax:
            mid = lb.lerp(ub, weight=0.5).floor()
            mid_idx = mid.long()

            mask = scan[need_adjust, mid_idx] + rhs[need_adjust] < 0
            lb[mask] = mid[mask]
            ub[~mask] = mid[~mask]
            counter += 1

        lb_int = lb.long()
        alpha = shifted[need_adjust, lb_int].addcdiv(
            scan[need_adjust, lb_int] + rhs[need_adjust],
            inequality[need_adjust, lb_int + 1],
            value=-1,
        )
        correction[need_adjust] = -torch.min(
            torch.max(-upper[need_adjust], alpha.unsqueeze(-1)),
            -lower[need_adjust],
        )

    return correction.mul_(delta.sign()).view(shape)


def project_l1_delta(inputs: Tensor,
                      delta: Tensor,
                      eps: Tensor) -> Tensor:
    """External wrapper for _l1_projection_box."""
    correction = _l1_projection_box(inputs, delta.clone(), eps)
    projected = delta.clone()
    projected.add_(correction)
    return projected


def delta_norm(delta: Tensor, norm: float) -> Tensor:
    """Calculate norm of perturbation (support Linf as max abs)."""
    flat = delta.flatten(1)
    if norm == float('inf'):
        return flat.abs().max(dim=1).values
    return flat.norm(p=norm, dim=1)


def project_l0_delta(delta: Tensor, epsilon: Tensor) -> Tensor:
    """In-place l0 projection"""
    delta = delta.flatten(1)
    delta_abs = delta.abs()
    # Handle scalar epsilon or tensor epsilon
    if epsilon.numel() == 1:
        epsilon = epsilon.long()
    else:
        epsilon = epsilon.long()
        
    thresholds = delta_abs.topk(k=epsilon.max().item(), dim=1).values.gather(1, (epsilon.unsqueeze(1) - 1).clamp_(min=0))
    delta[delta_abs < thresholds] = 0
    return delta



def initialize_perturbation(inputs: Tensor, eps: Tensor, norm: float) -> Tensor:
    """
    Generate a random perturbation on the boundary of the epsilon-ball 
    (or projected within it for L1) for diverse initialization.
    """
    batch_size = len(inputs)
    view = lambda t: _batch_view(t, inputs.ndim)
    
    # Ensure eps is a tensor of correct shape
    if not isinstance(eps, Tensor):
         eps = torch.full((batch_size,), float(eps), device=inputs.device)
    elif eps.ndim == 0:
         eps = eps.expand(batch_size)
    
    if norm == float('inf'):
        t = 2 * torch.rand_like(inputs) - 1
        denom = t.flatten(1).norm(p=float('inf'), dim=1).clamp_(min=1e-12)
        x_adv = inputs + t * view(eps / denom)
        
    elif norm == 2:
        t = torch.randn_like(inputs)
        denom = t.flatten(1).norm(p=2, dim=1).clamp_(min=1e-12)
        x_adv = inputs + t * view(eps / denom)
        
    elif norm == 1:
        t = torch.randn_like(inputs)
        delta = project_l1_delta(inputs, t, eps)
        x_adv = inputs + delta
        
    elif norm == 0:
        # L0 Random Init: random dense noise projected to k-sparsity
        t = torch.randn_like(inputs)
        delta = t.clone()
        shape = delta.shape
        inputs_flat = inputs.flatten(1)
        
        # Project delta to be k-sparse
        delta_flat = project_l0_delta(delta, eps)
        
        inputs_flat = inputs_flat + delta_flat
        x_adv = inputs_flat.view(shape)
        
    else:
        raise ValueError(f"Unsupported norm {norm}")
        
    return x_adv.clamp_(0, 1)
