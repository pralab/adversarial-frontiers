from typing import Dict, Type, Callable, List, Union, Any
from .base_attack import BaseAttack, AttackWrapper

# Registry stores dicts: {'factory': cls, 'norms': [], 'targeted': bool, 'description': str}
ATTACK_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_attack(
    name: str, norms: List[str] = [], targeted: bool = False, description: str = ""
):
    def decorator(cls_or_func):
        ATTACK_REGISTRY[name] = {
            "factory": cls_or_func,
            "norms": norms,
            "targeted": targeted,
            "description": description,
        }
        return cls_or_func

    return decorator


def create_attack(name: str, model, **kwargs) -> BaseAttack:
    if name not in ATTACK_REGISTRY:
        raise ValueError(
            f"Attack '{name}' not found. Available: {list(ATTACK_REGISTRY.keys())}"
        )

    entry = ATTACK_REGISTRY[name]
    
    targeted_req = kwargs.get('targeted', False)
    if targeted_req and not entry['targeted']:
        raise ValueError(f"Attack '{name}' does not support targeted mode.")
    
    factory = entry["factory"]

    # If generic function, wrap it
    if isinstance(factory, type) and issubclass(factory, BaseAttack):
        return factory(model, **kwargs)

    return AttackWrapper(model, factory, **kwargs)


# --- Explicit Registration ---
# Importing wrappers to register them

try:
    from .adv_lib.wrapper import AdvLibWrapper
    from .adv_lib.attacks import (
        PDPGDWrapper,
        ALMAWrapper,
        FABWrapper,
        DDNWrapper,
        PDGDWrapper,
        SigmaZeroWrapper,
        FMNAdvLibWrapper,
        VFGAWrapper
    )

    register_attack(
        "pdpgd",
        norms=["Linf", "L2", "L1", "L0"],
        targeted=True,
        description="Primal-Dual PGD",
    )(PDPGDWrapper)
    register_attack(
        "alma",
        norms=["L1", "L2"],
        targeted=True,
        description="Augmented Lagrangian Method",
    )(ALMAWrapper)
    register_attack(
        "fab",
        norms=["Linf", "L2", "L1"],
        targeted=False,
        description="Fast Adaptive Boundary Attack",
    )(FABWrapper)
    register_attack(
        "ddn", norms=["L2"], targeted=True, description="Decoupled Direction and Norm"
    )(DDNWrapper)

    register_attack(
        "pdgd", norms=["L2"], targeted=True, description="Primal-Dual Gradient Descent"
    )(PDGDWrapper)
    register_attack(
        "sigma_zero_advlib",
        norms=["L0"],
        targeted=False,
        description="Sigma Zero (L0) - AdvLib",
    )(SigmaZeroWrapper)
    register_attack(
        "vfga",
        norms=["L0"],
        targeted=False,
        description="Voting Folded Gaussian Attack - AdvLib",
    )(VFGAWrapper)
    register_attack(
        "fmn_advlib",
        norms=["Linf", "L2", "L1", "L0"],
        targeted=True,
        description="FMN - AdvLib",
    )(FMNAdvLibWrapper)
except ImportError as e:
    pass

try:
    from .custom.sigma_zero import (
        get_attack as sigma_zero_factory,
        get_attack_star as sigma_zero_star_factory,
    )

    register_attack(
        "sigma_zero",
        norms=["L0"],
        targeted=True,
        description="Sigma Zero (L0) - Custom",
    )(sigma_zero_factory)
    register_attack(
        "sigma_zero_star",
        norms=["L0"],
        targeted=True,
        description="Sigma Zero Star (sigma=1.0, th=0.1)",
    )(sigma_zero_star_factory)
except ImportError:
    pass

try:
    from .custom.fmn import (
        get_attack as fmn_factory,
        get_attack_ca_100,
    )

    register_attack(
        "fmn",
        norms=["Linf", "L2", "L1", "L0"],
        targeted=True,
        description="Fast Minimum-Norm (FMN) - Custom",
    )(fmn_factory)
    register_attack(
        "fmn_ca_100",
        norms=["Linf", "L2", "L1", "L0"],
        targeted=True,
        description="FMN with scheduler period 100",
    )(get_attack_ca_100)
except ImportError:
    pass

try:
    from .custom.apgd_min import (
        get_attack as apgd_min_factory,
        get_attack_ce,
        get_attack_dlr,
        get_attack_ce_ca100,
        get_attack_dlr_ca100,
    )

    register_attack(
        "apgd_min",
        norms=["Linf", "L2", "L1"],
        targeted=True,
        description="APGD-Min (Linf/L2/L1) - defaults to DLR",
    )(apgd_min_factory)
    register_attack(
        "apgd_min_ce",
        norms=["Linf", "L2", "L1"],
        targeted=True,
        description="APGD-Min with CE loss",
    )(get_attack_ce)
    register_attack(
        "apgd_min_dlr",
        norms=["Linf", "L2", "L1"],
        targeted=True,
        description="APGD-Min with DLR loss",
    )(get_attack_dlr)
    register_attack(
        "apgd_min_ce_ca100",
        norms=["Linf", "L2", "L1"],
        targeted=True,
        description="APGD-Min (CE) with scheduler period 100",
    )(get_attack_ce_ca100)
    register_attack(
        "apgd_min_dlr_ca100",
        norms=["Linf", "L2", "L1"],
        targeted=True,
        description="APGD-Min (DLR) with scheduler period 100",
    )(get_attack_dlr_ca100)
except ImportError:
    pass
