import time
import warnings
from functools import wraps
from typing import Callable, Optional, Tuple

import torch
from adv_lib.utils.attack_utils import _default_metrics
from torch import Tensor, nn
from torch.nn import functional as F
from utils.memory import get_memory_tracker

class BenchModel(nn.Module):
    def __init__(self, model: nn.Module, enforce_box: bool = True, num_max_propagations: Optional[int] = None,
                 patience: Optional[int] = None, patience_threshold: float = 1.0,
                 checkpoint_interval: int = 100):
        super(BenchModel, self).__init__()
        self.enforce_box = enforce_box
        self.num_max_propagations = num_max_propagations
        self.patience = patience
        self.patience_threshold = patience_threshold
        self.checkpoint_interval = checkpoint_interval

        self.model = model
        model.register_full_backward_hook(self.backward_hook)
        self.num_classes = None
        self._benchmark_mode = False

    def forward(self, input: Tensor) -> Tensor:
        if self.enforce_box:
            input = input.clamp(min=0, max=1)

        if not self._benchmark_mode:
            return self.model(input)

        self.match_input(input=input)
        # Always run full model to prevent gradient starvation/momentum drift in Notorch attacks
        output = self.model(input)

        if self._benchmark_mode:
            # Accounting only
            query_mask = self.can_query_mask()
            self.add_queries(query_mask=query_mask, counter=self.num_forwards)
            self.track_optimization(input=input, output=output, query_mask=query_mask)

        return output

    def backward_hook(self, module, grad_input: Tuple[Tensor], grad_output: Tuple[Tensor]) -> Optional[Tuple[Tensor]]:
        if not self._benchmark_mode:
            return

        if self._benchmark_mode:
            # Logic decoupled: gradients flow naturally because we ran full batch.
            # We just need to track the backward counts for active samples.
            query_mask = self.can_query_mask()
            if query_mask.any():
                self.add_queries(query_mask=query_mask, counter=self.num_backwards)

        return grad_input

    def reset_counters(self):
        self.num_forwards = torch.zeros_like(self.labels, dtype=torch.float32)
        self.num_backwards = torch.zeros_like(self.labels, dtype=torch.float32)

    def reset_checkpoint_state(self):
        """Reset checkpoint state for a new variant (restart/target) run.

        This allows each variant (rst1, rst2, top1, top2, etc.) to have
        its own independent checkpoint sequence.
        """
        self._per_sample_ckpt = {}
        self.current_variant = 'main'

        self._elapsed_time = None
        self._bench_time = 0
        if hasattr(self, '_start_time'):
            delattr(self, '_start_time')

    def _record_sample_threshold(self, i: int, threshold: int):
        """Record sample i's current state into the threshold-keyed checkpoint.

        Each threshold entry is initialized lazily on first use with inf/zero
        placeholders for all samples. Only sample i's cells are written here,
        so every sample fills its own column independently (asynchronous
        checkpointing): cell (threshold, j) reflects j's best distance at the
        moment j itself crossed `threshold` queries, not when some other sample did.
        """
        if threshold not in self._per_sample_ckpt:
            self._per_sample_ckpt[threshold] = {
                'min_dist': {k: torch.full((self.batch_size,), float('inf'))
                             for k in self.min_dist},
                'queries':       torch.zeros(self.batch_size),
                'num_forwards':  torch.zeros(self.batch_size),
                'num_backwards': torch.zeros(self.batch_size),
                'adv_found':     torch.zeros(self.batch_size, dtype=torch.bool),
            }
        entry = self._per_sample_ckpt[threshold]
        for k, v in self.min_dist.items():
            entry['min_dist'][k][i] = v[i].cpu().item()
        entry['queries'][i]       = (self.num_forwards[i] + self.num_backwards[i]).cpu().item()
        entry['num_forwards'][i]  = self.num_forwards[i].cpu().item()
        entry['num_backwards'][i] = self.num_backwards[i].cpu().item()
        entry['adv_found'][i]     = self.adv_found[i].cpu().item()

    def _check_per_sample_thresholds(self):
        """Check each sample's query count against its next threshold.

        Active samples are checked against their own query count (standard).
        Excluded samples (permanently dropped from the attack's sub-batch, e.g.
        VFGA after finding an adversarial) are checked against the global maximum
        query count — the furthest any sample has advanced.  This writes their
        carry-forward best distance at every threshold the batch has crossed,
        ensuring the convergence matrix is filled in during the run rather than
        needing a post-hoc flush.
        """
        total_queries = (self.num_forwards + self.num_backwards).cpu()
        global_max = total_queries.max().item()

        for i in range(self.batch_size):
            # Active samples use their own query count; excluded ones use global max
            ref = total_queries[i].item() if self._active[i].item() else global_max
            while self._next_threshold[i].item() <= ref:
                self._record_sample_threshold(i, int(self._next_threshold[i].item()))
                self._next_threshold[i] += self.checkpoint_interval

    def add_queries(self, query_mask: Tensor, counter: Tensor) -> None:
        counter.index_add_(dim=0, index=self._indices, source=query_mask.to(counter.dtype))

    @property
    def is_out_of_query_budget(self) -> bool:
        if self.num_max_propagations is None:
            return False

        return ((self.num_forwards + self.num_backwards) >= self.num_max_propagations).all()

    def timeit(func):

        @wraps(func)
        def timeit_wrapper(self, *args, **kwargs):
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    torch.cuda.synchronize()
                    self._bench_start_event.record()
            result = func(self, *args, **kwargs)
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    self._bench_end_event.record()
                    torch.cuda.synchronize()
                    self._bench_time += self._bench_start_event.elapsed_time(self._bench_end_event) / 1000
            return result

        return timeit_wrapper

    @timeit
    def match_input(self, input: Tensor) -> None:
        if len(input) == len(self.inputs):
            # Full batch assumed to be in the same order as self.inputs (holds for all
            # benchmark attacks that process the full batch: PDPGD, FMN, APGD, sigma-zero, …).
            # Avoids the O(N²) pairwise distance computation and eliminates cross-sample
            # query misattribution caused by large minimum-norm perturbations.
            self._indices = torch.arange(len(input), device=input.device)
        else:
            # Sub-batch path: attack passes a strict subset of samples (e.g. AutoAttack
            # internals progressively remove found adversarials). Use nearest-neighbor
            # matching; safe here because epsilon-constrained attacks stay close to their
            # respective originals.
            input_view = input.view(-1, 1, *self.inputs.shape[1:])
            pairwise_distances = self.tracking_metric(input_view, self.inputs.unsqueeze(0), dim=2)
            self._indices = pairwise_distances.argmin(dim=1)

        # Mark samples absent from this call as permanently excluded.
        # Once excluded a sample never re-enters _active, so _check_per_sample_thresholds
        # can use the global query clock to carry its best distance forward.
        currently_active = torch.zeros(self.batch_size, dtype=torch.bool)
        currently_active[self._indices.cpu()] = True
        self._active &= currently_active

    @timeit
    def can_query_mask(self) -> Tensor:
        if not self._benchmark_mode:
            return torch.ones_like(self._indices, dtype=torch.bool)

        # Check explicit stop (patience)
        is_stopped = self.early_stopped[self._indices]

        # Check query budget
        if self.num_max_propagations is not None:
            total_queries = self.num_forwards[self._indices] + self.num_backwards[self._indices]
            unique, counts = self._indices.unique(return_counts=True)
            # an attack can query several times a single sample => need to generate a mask that will only allow querying the
            # first occurrences of a samples up to the num_max_propagations limit
            # e.g. indices = [0, 0, 0, 1] => total_queries = [0, 1, 2, 0]
            if (counts > 1).any():
                for u, c in zip(unique, counts):
                    mask = self._indices == u
                    total_queries[mask] += torch.arange(c, dtype=total_queries.dtype, device=total_queries.device)

            budget_allowed = total_queries < self.num_max_propagations
        else:
            budget_allowed = torch.ones_like(self._indices, dtype=torch.bool)

        return budget_allowed & (~is_stopped)

    def start_tracking(self, inputs: Tensor, labels: Tensor, targeted: bool, tracking_metric: Callable,
                       tracking_model_norm: str, targets: Optional[Tensor] = None,
                       save_advx: bool = False) -> None:
        assert len(inputs) == len(labels)
        if targets is not None: assert len(inputs) == len(targets)
        self.inputs = inputs
        self.labels = labels
        self.batch_size = len(inputs)
        self.device = inputs.device
        self.targeted = targeted
        self.targets = targets

        # check if inputs are already adversarial (i.e. misclassified for untargeted)
        logits = self.forward(inputs)
        self.num_classes = logits.shape[1]
        predictions = logits.argmax(dim=1)
        self.correct = predictions == labels
        self.ori_success = (predictions == targets) if targeted else (predictions != labels)

        self.one_hot = F.one_hot(targets if targeted else labels, num_classes=self.num_classes)
        self.one_hot.mul_(-1 if targeted else 1)  # add or subtract the one-hot labels depending on mode

        # init metrics
        self.reset_counters()
        self.adv_found = torch.zeros(self.batch_size, device=self.device, dtype=torch.bool)
        self.tracking_metric = tracking_metric
        self.tracking_model_norm = tracking_model_norm
        self.metrics = _default_metrics
        self.min_dist = {m: torch.full((self.batch_size,), float('inf'), device=self.device) for m in self.metrics}
        self.best_adv_labels = torch.full((self.batch_size,), -1, device=self.device, dtype=torch.long)
        self._save_advx = save_advx
        if save_advx:
            self.best_adv = inputs.clone()  # initialized to originals; updated whenever min_dist improves
        self.best_adv = inputs.clone()  # initialized to originals; updated whenever min_dist improves

        # Early stopping init
        self.patience_counters = torch.zeros(self.batch_size, device=self.device, dtype=torch.long)
        self.ref_distances = torch.full((self.batch_size,), float('inf'), device=self.device) # ref distance for patience
        self.early_stopped = torch.zeros(self.batch_size, device=self.device, dtype=torch.bool)

        # Per-sample convergence checkpointing
        self._next_threshold = torch.full((self.batch_size,), float(self.checkpoint_interval))
        self._per_sample_ckpt = {}
        # Track which samples are still active (present in _indices).
        # Once a sample disappears from _indices it is permanently excluded.
        self._active = torch.ones(self.batch_size, dtype=torch.bool)

        for dists in self.min_dist.values():
            dists.masked_fill_(self.ori_success, 0)  # replace minimum distances with 0 for already adversarial inputs

        if self.ori_success.any():
            self.best_adv_labels[self.ori_success] = predictions[self.ori_success]

        # timing objects
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                self._attack_start_event = torch.cuda.Event(enable_timing=True)
                self._attack_end_event = torch.cuda.Event(enable_timing=True)
                self._bench_start_event = torch.cuda.Event(enable_timing=True)  # to account for BenchModel time spent tracking
                self._bench_end_event = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
        else:
            self._attack_start_time = time.time()

        self._benchmark_mode = True
        self._elapsed_time = None
        self._bench_time = 0
        self.start_timing()

    def end_tracking(self) -> None:
        self.stop_timing()
        # Always record a "final" snapshot with full metadata
        if hasattr(self, 'num_forwards') and hasattr(self, 'num_backwards'):
            peak_memory = 0.0
            if hasattr(self, 'device'):
                peak_memory = get_memory_tracker().get_peak_memory_mb(self.device)
            final_entry = {
                'min_dist': {k: v.clone().detach().cpu() for k, v in self.min_dist.items()},
                'queries': (self.num_forwards + self.num_backwards).clone().detach().cpu(),
                'num_forwards': self.num_forwards.clone().detach().cpu(),
                'num_backwards': self.num_backwards.clone().detach().cpu(),
                'adv_found': self.adv_found.clone().detach().cpu(),
                'elapsed_time': self.elapsed_time,
                'peak_memory_mb': peak_memory,
                'best_adv_labels': self.best_adv_labels.clone().detach().cpu(),
                'labels': self.labels.clone().detach().cpu(),
            }
            if getattr(self, '_save_advx', False) and hasattr(self, 'best_adv'):
                final_entry['best_adv'] = self.best_adv.clone().detach().cpu()
            if getattr(self, 'targeted', False) and hasattr(self, 'targets') and self.targets is not None:
                final_entry['target_app'] = self.targets.clone().detach().cpu()
            self._per_sample_ckpt['final'] = final_entry
        self._benchmark_mode = False

    @timeit
    def track_optimization(self, input: Tensor, output: Tensor, query_mask: Tensor) -> None:
        if self.enforce_box and ((input < -1e-7).any() or (input > 1 + 1e-7).any()):
            warnings.warn(f"Adversarial examples out of [0, 1] range during optimization! Min: {input.min():.4f}, Max: {input.max():.4f}")

        if self.is_out_of_query_budget:
            self.stop_timing()
            warnings.warn(f'Out of query budget ({self.num_max_propagations}) => stop timer.')

        predictions = output.argmax(dim=1)
        success = (predictions == self.targets[self._indices]) if self.targeted else (
                predictions != self.labels[self._indices])

        success = success & query_mask

        self.adv_found[self._indices] |= success

        if success.any():
            input = input.detach()
            distances = torch.full_like(self._indices, float('inf'), dtype=torch.float)
            distances[success] = self.tracking_metric(self.inputs[self._indices][success], input[success], dim=1)
            better_distance = distances < self.min_dist[self.tracking_model_norm][self._indices]
            success.logical_and_(better_distance)

            if success.any():  # update self.min_dist
                success_indices = self._indices[success]
                input_indices = torch.arange(len(input), dtype=torch.long, device=input.device)
                unique = success_indices.unique()
                for u in unique:  # find index of best adv for each original sample
                    indices_mask = self._indices == u
                    best_distance_index = input_indices[indices_mask][distances[indices_mask].argmin()]
                    indices_mask[best_distance_index] = False  # switch success to False for all but best input
                    success[indices_mask] = False

                mask = torch.zeros_like(self.labels, dtype=torch.bool).index_fill_(dim=0, index=unique, value=True)
                for metric, metric_func in self.metrics.items():
                    self.min_dist[metric][mask] = metric_func(self.inputs[mask], input[success], dim=1)

                self.best_adv_labels[mask] = predictions[success]
                if self._save_advx:
                    self.best_adv[mask] = input[success].detach().clone()

        # --- Per-Sample Threshold Checkpointing ---
        self._check_per_sample_thresholds()

        # --- Patience Logic ---
        if self.patience is not None:
            current_best = self.min_dist[self.tracking_model_norm]
            active_sample_ids = self._indices[query_mask].unique()

            if len(active_sample_ids) > 0:
                curr_bests = current_best[active_sample_ids]
                refs = self.ref_distances[active_sample_ids]

                # If ref=inf, any finite curr is an improvement.
                # Treat (inf, inf) state as "improved" to not count patience against samples seeking first solution.
                improved = (curr_bests < (refs * (1 - self.patience_threshold))) | curr_bests.isinf()

                self.ref_distances[active_sample_ids[improved]] = curr_bests[improved]
                self.patience_counters[active_sample_ids[improved]] = 0
                self.patience_counters[active_sample_ids[~improved]] += 1
                stopped_now = self.patience_counters[active_sample_ids] >= self.patience

                if stopped_now.any():
                    # Mark as stopped
                    newly_stopped_ids = active_sample_ids[stopped_now]
                    self.early_stopped[newly_stopped_ids] = True

    def start_timing(self) -> None:
        if self.device.type == 'cuda':
            self._attack_start_event.record()
        else:
            self._start_time = time.time()

    def stop_timing(self) -> None:
        if self.device.type == 'cuda':
            self._attack_end_event.record()
            torch.cuda.synchronize()
            self._elapsed_time = self._attack_start_event.elapsed_time(
                self._attack_end_event) / 1000  # times for cuda Events are in milliseconds
        else:
            self._elapsed_time = time.time() - self._start_time

    @property
    def elapsed_time(self) -> float:
        if self._benchmark_mode or self._elapsed_time is None:
            self.stop_timing()

        return self._elapsed_time - self._bench_time
