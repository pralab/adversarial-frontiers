from typing import Union


# Standard reference epsilon values for robustness benchmarks
REF_EPS = {
    'cifar10': {
        'L0': 12,
        'L1': 12.0,
        'L2': 0.5,
        'Linf': 8/255
    },
    'cifar100': {
        'L0': 12,
        'L1': 12.0,
        'L2': 0.5,
        'Linf': 8/255
    },
    'imagenet': {
        'L0': 40.0,
        'L1': 40.0,
        'L2': 3.0,
        'Linf': 4/255
    },
    'imagenet-nips': {
        'L0': 40.0,
        'L1': 40.0,
        'L2': 3.0,
        'Linf': 4/255
    },
    'imagenet_nips': {
        'L0': 40.0,
        'L1': 40.0,
        'L2': 3.0,
        'Linf': 4/255
    },
    'imagenet-5k': {
        'L0': 40.0,
        'L1': 40.0,
        'L2': 3.0,
        'Linf': 4/255
    },
    'imagenet-v2': {
        'L0': 40.0,
        'L1': 40.0,
        'L2': 3.0,
        'Linf': 4/255
    },
    'cifar10.1': {
        'L0': 12,
        'L1': 12.0,
        'L2': 0.5,
        'Linf': 8/255
    },
    'cifar10-1': {
        'L0': 12,
        'L1': 12.0,
        'L2': 0.5,
        'Linf': 8/255
    },
    'mnist': {
        'Linf': 0.3,
        'L2': 2.0
    }
}

def normalize_norm(norm: Union[str, int, float], target_lib: str = 'standard') -> Union[str, float]:
    """
    Normalize norm identifiers.
    
    Args:
        norm: Input norm (0, 1, 2, 'inf', 'Linf', etc.)
        target_lib: Target library format ('standard', 'autoattack', 'adv_lib', 'pt')
        
    Returns:
        Normalized norm.
    """
    s_norm = str(norm).lower()
    
    if s_norm in ['inf', 'linf']:
        if target_lib == 'autoattack': return 'Linf'
        if target_lib == 'adv_lib': return float('inf')
        return float('inf')
        
    if s_norm in ['2', 'l2']:
        if target_lib == 'autoattack': return 'L2'
        if target_lib == 'adv_lib': return 2.0
        return 2.0
        
    if s_norm in ['1', 'l1']:
        if target_lib == 'autoattack': return 'L1'
        if target_lib == 'adv_lib': return 1.0
        return 1.0
        
    if s_norm in ['0', 'l0']:
        if target_lib == 'autoattack': return 'L0' # AA doesn't support L0 usually, but format wise
        if target_lib == 'adv_lib': return 0.0
        return 0.0
        
    return norm # Fallback
