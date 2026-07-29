import adv_lib.attacks
from .wrapper import AdvLibWrapper

class PDPGDWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        if kwargs.get('norm') == 'L0':
             # L2/3 proximal operator preferred for L0 minimization
             kwargs['proximal_operator'] = 23
        super().__init__(model, attack_function=adv_lib.attacks.pdpgd, **kwargs)

class ALMAWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.alma, **kwargs)

class FABWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.fab, **kwargs)
        
class DDNWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.ddn, **kwargs)

class PDGDWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.pdgd, **kwargs)

class SigmaZeroWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        try:
            func = adv_lib.attacks.sigma_zero
        except AttributeError:
             # Fallback or specific import if needed, but assuming standard structure
             from adv_lib.attacks.sigma_zero import sigma_zero as func
        super().__init__(model, attack_function=func, **kwargs)

class FMNAdvLibWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.fmn, **kwargs)

class VFGAWrapper(AdvLibWrapper):
    def __init__(self, model, **kwargs):
        super().__init__(model, attack_function=adv_lib.attacks.vfga, **kwargs)
