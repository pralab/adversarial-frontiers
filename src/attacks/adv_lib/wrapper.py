import torch
from utils.norms import normalize_norm
from ..base_attack import BaseAttack

class AdvLibWrapper(BaseAttack):
    """
    Wrapper for attacks from the adv-lib library.
    Assumes standard adv-lib function signature: func(model, inputs, labels, **kwargs)
    
    Common interface: All attacks should accept 'targets' parameter for targeted mode.
    If the underlying attack doesn't have 'targets' param but has 'targeted', we swap
    labels with targets and set targeted=True.
    """
    def __init__(self, model, attack_function, **kwargs):
        super().__init__(model, **kwargs)
        self.attack_function = attack_function

    def __call__(self, inputs: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
        # Check devices
        model_device = next(self.model.parameters()).device
        if inputs.device != model_device:
            raise RuntimeError(f"AdvLibWrapper: Inputs ({inputs.device}) and Model ({model_device}) must be on same device!")
        combined_kwargs = self.kwargs.copy()
        combined_kwargs.update(kwargs)

        targets = combined_kwargs.pop('targets', None)
        if targets is not None:
            import inspect
            sig = inspect.signature(self.attack_function)
            params = sig.parameters
            if 'targets' not in params:
                labels = targets
                if 'targeted' in params:
                    combined_kwargs['targeted'] = True

        if 'norm' in combined_kwargs:
            norm_val = combined_kwargs.pop('norm')
            import inspect
            sig = inspect.signature(self.attack_function)
            params = sig.parameters

            if 'distance' in params and 'distance' not in combined_kwargs:
                if norm_val in ['L1', 'L2', 'Linf']:
                    combined_kwargs['distance'] = norm_val.lower()
                else:
                    combined_kwargs['distance'] = str(norm_val).lower()

            elif 'norm' in params and 'norm' not in combined_kwargs:
                if norm_val == 'Linf':
                    combined_kwargs['norm'] = float('inf')
                elif norm_val == 'L2':
                    combined_kwargs['norm'] = 2.0
                elif norm_val == 'L1':
                    combined_kwargs['norm'] = 1.0
                elif norm_val == 'L0':
                    combined_kwargs['norm'] = 0.0
                else:
                    try:
                        combined_kwargs['norm'] = float(norm_val)
                    except ValueError:
                        combined_kwargs['norm'] = norm_val

        if 'steps' in combined_kwargs:
            if 'inspect' not in locals(): import inspect
            sig = inspect.signature(self.attack_function)
            params = sig.parameters

            steps_val = combined_kwargs['steps'] # Don't pop yet

            mapped = False
            if 'nb_iter' in params:
                combined_kwargs['nb_iter'] = steps_val
                mapped = True
            elif 'n_iter' in params:
                combined_kwargs['n_iter'] = steps_val
                mapped = True
            elif 'num_steps' in params:
                combined_kwargs['num_steps'] = steps_val
                mapped = True

            if mapped:
                if 'steps' not in params:
                    combined_kwargs.pop('steps')
            else:
                if 'steps' not in params:
                    pass


        if 'inspect' not in locals(): import inspect
        sig = inspect.signature(self.attack_function)
        params = sig.parameters

        if 'targeted' in params and 'targeted' not in combined_kwargs:
            combined_kwargs['targeted'] = getattr(self, 'targeted', False)

        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        if not has_var_keyword:
            keys_to_remove = []
            for k in combined_kwargs.keys():
                if k not in params:
                    keys_to_remove.append(k)
            for k in keys_to_remove:
                del combined_kwargs[k]
        else:
            if 'targets' in combined_kwargs and 'targets' not in params:
                del combined_kwargs['targets']


        try:
            return self.attack_function(self.model, inputs, labels, **combined_kwargs)
        except KeyError as e:
            print(f"Warning: Attack {self.attack_function.__name__} from adv-lib likely does not support the requested configuration (e.g. norm '{self.kwargs.get('norm', kwargs.get('norm', 'unknown'))}'). Error: {e}")
            return inputs.clone()
