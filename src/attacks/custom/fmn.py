"""Fast Minimum-Norm (FMN) attack with PyTorch SGD + cosine scheduler."""

import math
from functools import partial
from typing import Optional, Union

import torch
from torch import Tensor, nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from adv_lib.utils.losses import difference_of_logits
from adv_lib.utils.projections import clamp_, l1_ball_euclidean_projection
from utils.init_utils import initialize_perturbation


def l0_projection_(delta: Tensor, epsilon: Tensor) -> Tensor:
    """In-place l0 projection."""
    flat = delta.flatten(1)
    flat_abs = flat.abs()
    eps_long = epsilon.long()
    max_k = int(eps_long.max().item())
    if max_k <= 0:
        flat.zero_()
        return flat
    thresholds = flat_abs.topk(k=max_k, dim=1).values.gather(
        1, (eps_long.unsqueeze(1) - 1).clamp_(min=0)
    )
    flat[flat_abs < thresholds] = 0
    flat[eps_long <= 0] = 0
    return flat


def l1_projection_(delta: Tensor, epsilon: Tensor) -> Tensor:
    """In-place l1 projection."""
    return l1_ball_euclidean_projection(x=delta.flatten(1), ε=epsilon, inplace=True)


def l2_projection_(delta: Tensor, epsilon: Tensor) -> Tensor:
    """In-place l2 projection."""
    flat = delta.flatten(1)
    l2_norms = flat.norm(p=2, dim=1, keepdim=True).clamp_(min=1e-12)
    flat.mul_(epsilon.unsqueeze(1) / l2_norms).clamp_(max=1)
    return flat


def linf_projection_(delta: Tensor, epsilon: Tensor) -> Tensor:
    """In-place linf projection."""
    flat = delta.flatten(1)
    eps_view = epsilon.unsqueeze(1)
    return clamp_(flat, lower=-eps_view, upper=eps_view)


def l0_mid_points(x0: Tensor, x1: Tensor, epsilon: Tensor) -> Tensor:
    n_features = x0[0].numel()
    delta = l0_projection_(delta=x1 - x0, epsilon=n_features * epsilon)
    return delta.view_as(x0).add_(x0)


def l1_mid_points(x0: Tensor, x1: Tensor, epsilon: Tensor) -> Tensor:
    threshold = (1 - epsilon).unsqueeze(1)
    delta = (x1 - x0).flatten(1)
    delta_abs = delta.abs()
    mask = delta_abs <= threshold
    mid_points = delta_abs.sub_(threshold).copysign_(delta)
    mid_points[mask] = 0
    return mid_points.view_as(x0).add_(x0)


def l2_mid_points(x0: Tensor, x1: Tensor, epsilon: Tensor) -> Tensor:
    return torch.lerp(x0.flatten(1), x1.flatten(1), weight=epsilon.unsqueeze(1)).view_as(x0)


def linf_mid_points(x0: Tensor, x1: Tensor, epsilon: Tensor) -> Tensor:
    eps_view = epsilon.unsqueeze(1)
    delta = clamp_((x1 - x0).flatten(1), lower=-eps_view, upper=eps_view)
    return delta.view_as(x0).add_(x0)


def _parse_norm(norm: Union[float, str]) -> float:
    if isinstance(norm, str):
        key = norm.lower()
        if key == "linf":
            return float("inf")
        if key == "l2":
            return 2.0
        if key == "l1":
            return 1.0
        if key == "l0":
            return 0.0
        return float(norm)
    return float(norm)


def fmn(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    norm: float,
    targeted: bool = False,
    steps: int = 10,
    alpha_init: float = 1.0,
    alpha_final: Optional[float] = None,
    gamma_init: float = 0.05,
    gamma_final: float = 0.001,
    starting_points: Optional[Tensor] = None,
    binary_search_steps: int = 10,
    random_init: bool = False,
    eps_init: Optional[Union[float, Tensor]] = None,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    scheduler_period: Optional[int] = None,
    **kwargs,
) -> Tensor:
    """FMN preserving AdvLib core update logic while using torch SGD + cosine LR."""
    del kwargs

    dual_projection_mid_points = {
        0.0: (None, l0_projection_, l0_mid_points),
        1.0: (float("inf"), l1_projection_, l1_mid_points),
        2.0: (2.0, l2_projection_, l2_mid_points),
        float("inf"): (1.0, linf_projection_, linf_mid_points),
    }

    if inputs.min() < 0 or inputs.max() > 1:
        raise ValueError("Input values should be in the [0, 1] range.")
    if steps <= 0:
        return inputs.clone()

    norm = _parse_norm(norm)
    if norm not in dual_projection_mid_points:
        raise ValueError(f"Unsupported norm for FMN: {norm}")

    device = inputs.device
    batch_size = len(inputs)
    batch_view = lambda t: t.view(batch_size, *([1] * (inputs.ndim - 1)))
    dual, projection, mid_point = dual_projection_mid_points[norm]

    alpha_final = alpha_init / 100 if alpha_final is None else alpha_final
    multiplier = 1 if targeted else -1

    if starting_points is not None:
        start_preds = model(starting_points).argmax(dim=1)
        is_adv = (start_preds == labels) if targeted else (start_preds != labels)
        if not is_adv.all():
            raise ValueError("Starting points are not all adversarial.")
        lower = torch.zeros(batch_size, device=device)
        upper = torch.ones(batch_size, device=device)
        for _ in range(binary_search_steps):
            epsilon = (lower + upper) / 2
            mid = mid_point(x0=inputs, x1=starting_points, epsilon=epsilon)
            preds = model(mid).argmax(dim=1)
            is_adv = (preds == labels) if targeted else (preds != labels)
            lower = torch.where(is_adv, lower, epsilon)
            upper = torch.where(is_adv, epsilon, upper)
        delta = mid_point(x0=inputs, x1=starting_points, epsilon=upper).sub_(inputs)
    elif random_init:
        if eps_init is not None:
            eps_start = eps_init
        elif norm == 0.0:
            eps_start = torch.ones(batch_size, device=device)
        else:
            eps_start = 0.01
        delta = initialize_perturbation(inputs, eps=eps_start, norm=norm).sub_(inputs)
    else:
        delta = torch.zeros_like(inputs)

    delta = delta.detach().clone()
    delta.requires_grad_(True)

    if norm == 0.0:
        epsilon = (
            torch.ones(batch_size, device=device)
            if starting_points is None
            else delta.flatten(1).norm(p=0, dim=1)
        )
    else:
        epsilon = torch.full((batch_size,), float("inf"), device=device)

    worst_norm = torch.maximum(inputs, 1 - inputs).flatten(1).norm(p=norm, dim=1)
    best_norm = worst_norm.clone()
    best_adv = inputs.clone()
    adv_found = torch.zeros(batch_size, dtype=torch.bool, device=device)

    optimizer = SGD([delta], lr=alpha_init, momentum=momentum, weight_decay=weight_decay)
    period = steps if scheduler_period is None else max(int(scheduler_period), 1)
    scheduler = CosineAnnealingLR(optimizer, T_max=period, eta_min=alpha_final)

    logit_diff_func = None
    for i in range(steps):
        cosine = (1 + math.cos(math.pi * i / period)) / 2
        gamma = gamma_final + (gamma_init - gamma_final) * cosine

        delta_norm = delta.data.flatten(1).norm(p=norm, dim=1)
        adv_inputs = inputs + delta
        logits = model(adv_inputs)
        pred_labels = logits.argmax(dim=1)

        if logit_diff_func is None:
            labels_infhot = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), float("inf"))
            logit_diff_func = partial(difference_of_logits, labels=labels, labels_infhot=labels_infhot)

        logit_diffs = logit_diff_func(logits=logits)
        loss = multiplier * logit_diffs

        is_adv = (pred_labels == labels) if targeted else (pred_labels != labels)
        is_smaller = delta_norm < best_norm
        is_both = is_adv & is_smaller
        adv_found.logical_or_(is_adv)
        best_norm = torch.where(is_both, delta_norm, best_norm)
        best_adv = torch.where(batch_view(is_both), adv_inputs.detach(), best_adv)

        optimizer.zero_grad()
        (-loss.sum()).backward()
        delta_grad = delta.grad.detach()

        if norm == 0.0:
            epsilon = torch.where(
                is_adv,
                torch.minimum(torch.minimum(epsilon - 1, (epsilon * (1 - gamma)).floor_()), best_norm),
                torch.maximum(epsilon + 1, (epsilon * (1 + gamma)).floor_()),
            )
            epsilon.clamp_(min=0)
        else:
            distance_to_boundary = loss.detach().abs_().div_(
                delta_grad.flatten(1).norm(p=dual, dim=1).clamp_(min=1e-12)
            )
            epsilon = torch.where(
                is_adv,
                torch.minimum(epsilon * (1 - gamma), best_norm),
                torch.where(adv_found, epsilon * (1 + gamma), delta_norm + distance_to_boundary),
            )

        epsilon = torch.minimum(epsilon, worst_norm)
        grad_l2_norms = delta_grad.flatten(1).norm(p=2, dim=1).clamp_(min=1e-12)
        delta.grad.data.div_(batch_view(grad_l2_norms))

        optimizer.step()
        scheduler.step()

        projection(delta=delta.data, epsilon=epsilon)
        delta.data.add_(inputs).clamp_(min=0, max=1).sub_(inputs)

    return best_adv


def get_attack(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    norm: Union[float, str] = float("inf"),
    steps: int = 10,
    **kwargs,
) -> Tensor:
    """FMN wrapper for minbench attack registry."""
    norm = _parse_norm(norm)
    if "eps_init" not in kwargs and "eps" in kwargs:
        kwargs["eps_init"] = kwargs.pop("eps")
    
    # Extract targeted/targets from kwargs for interface compatibility
    targeted = kwargs.pop("targeted", False)
    targets = kwargs.pop("targets", None)
    
    attack_labels = targets if (targeted and targets is not None) else labels
    return fmn(model, inputs, attack_labels, norm=norm, targeted=targeted, steps=steps, **kwargs)


def get_attack_ca_100(*args, **kwargs):
    kwargs["scheduler_period"] = 100
    kwargs.setdefault("steps", 100)
    return get_attack(*args, **kwargs)
