from abc import ABC, abstractmethod
from typing import Callable, Any, Dict, Optional
import torch
import torch.nn as nn

class BaseAttack(ABC):
    """
    Abstract base class for all attacks in new_minbench.
    """
    
    def __init__(self, model: nn.Module, **kwargs):
        self.model = model
        self.kwargs = kwargs

    @abstractmethod
    def __call__(self, inputs: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Run the attack.
        
        Args:
            inputs: Clean inputs (B, C, H, W).
            labels: True labels (B,).
            **kwargs: Extra args.
            
        Returns:
            Adversarial examples (B, C, H, W).
        """
        pass

class AttackWrapper(BaseAttack):
    """
    Generic wrapper to adapt any callable attack to the BaseAttack interface.
    
    Common interface: All attacks should accept 'targets' parameter for targeted mode.
    If the underlying attack doesn't have 'targets' param, we swap labels with targets.
    """
    
    def __init__(self, model: nn.Module, attack_callable: Callable, **kwargs):
        super().__init__(model, **kwargs)
        self.attack_callable = attack_callable
        
    def __call__(self, inputs: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
        # Merge init kwargs with call kwargs (call takes precedence)
        merged_kwargs = {**self.kwargs, **kwargs}
        
        # Handle 'targets' parameter for common interface
        # If 'targets' is provided, swap labels with targets for attacks that don't support it
        targets = merged_kwargs.pop('targets', None)
        if targets is not None:
            import inspect
            sig = inspect.signature(self.attack_callable)
            params = sig.parameters
            
            if 'targets' not in params:
                # Attack doesn't support 'targets' directly - swap labels
                labels = targets
                if 'targeted' in params and 'targeted' not in merged_kwargs:
                    merged_kwargs['targeted'] = True
            else:
                # Attack supports 'targets' natively - pass it through
                merged_kwargs['targets'] = targets
        
        try:
             return self.attack_callable(self.model, inputs, labels, **merged_kwargs)
        except TypeError:
             # Fallback: maybe it doesn't take model?
             return self.attack_callable(inputs, labels, **merged_kwargs)
