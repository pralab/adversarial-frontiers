import torch
import gc
import sys
import os
import datetime
import tracemalloc
from contextlib import contextmanager
from typing import Optional, Dict, Any

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


@contextmanager
def handle_cuda_oom(log_file=None):
    """
    Context manager to handle CUDA OOM errors.
    If an OOM error is caught, it clears the cache, logs the error,
    and exits the program with success code (0) to allow subsequent
    commands in a shell script to proceed.
    """
    try:
        yield
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        if "out of memory" in str(e):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            print(f"CUDA OOM caught: {e}", file=sys.stderr)
            if log_file:
                try:
                    os.makedirs(os.path.dirname(log_file), exist_ok=True)
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(log_file, "a") as f:
                        f.write(f"[{timestamp}] OOM Error: {str(e)}\n")
                    print(f"Logged OOM to {log_file}")
                except Exception as log_err:
                    print(f"Failed to log OOM error: {log_err}")
            sys.exit(0)
        else:
            raise e


@contextmanager
def track_memory_peak(device: torch.device, memory_tracker: Optional['MemoryTracker'] = None):
    """
    Context manager for tracking peak memory usage during a code block.

    Args:
        device: The device to track memory for (cuda, mps, or cpu)
        memory_tracker: Optional MemoryTracker instance to use

    Yields:
        Dict that will be populated with 'peak_memory_mb' after the block completes

    Example:
        with track_memory_peak(device) as mem_stats:
            result = attack(inputs, labels)
        print(f"Peak memory: {mem_stats['peak_memory_mb']:.2f} MB")
    """
    tracker = memory_tracker if memory_tracker is not None else get_memory_tracker()
    tracker.reset_peak(device)
    stats = {'peak_memory_mb': 0.0}
    try:
        yield stats
    finally:
        stats['peak_memory_mb'] = tracker.get_peak_memory_mb(device)


class MemoryTracker:
    """
    Tracks peak memory usage for CUDA, MPS (Apple Silicon), and CPU devices.

    Supports per-attack-run memory tracking with reset capability for
    accurate measurement of individual restarts and target ranks.
    """

    def __init__(self):
        self._cpu_tracing = False
        self._cpu_start_snapshot = None

    def supports_memory_tracking(self, device: torch.device) -> bool:
        """Check if memory tracking is supported for the given device."""
        if device.type == 'cuda' and torch.cuda.is_available():
            return True
        elif device.type == 'mps' and torch.backends.mps.is_available():
            return True
        elif device.type == 'cpu':
            return True
        return False

    def reset_peak(self, device: torch.device) -> None:
        """
        Reset peak memory statistics for the given device.
        Call this before each attack run/restart to get accurate per-run memory.
        """
        if device.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == 'mps' and hasattr(torch.mps, 'reset_peak_memory'):
            torch.mps.reset_peak_memory()
        elif device.type == 'cpu':
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            tracemalloc.start()
            self._cpu_tracing = True

    def get_peak_memory_mb(self, device: torch.device) -> float:
        """
        Get peak memory usage in MB for the given device.

        Returns:
            Peak memory in MB, or 0.0 if tracking not supported/failed.
        """
        try:
            if device.type == 'cuda' and torch.cuda.is_available():
                peak_bytes = torch.cuda.max_memory_allocated(device)
                return peak_bytes / (1024 ** 2)
            elif device.type == 'mps':
                if hasattr(torch.mps, 'current_allocated_memory'):
                    current_bytes = torch.mps.current_allocated_memory()
                    return current_bytes / (1024 ** 2)
                else:
                    return 0.0
            elif device.type == 'cpu' and self._cpu_tracing:
                current, peak = tracemalloc.get_traced_memory()
                return peak / (1024 ** 2)
            return 0.0
        except Exception as e:
            print(f"Warning: Failed to get peak memory for {device}: {e}", file=sys.stderr)
            return 0.0

    def get_total_memory_mb(self, device: torch.device) -> float:
        """Get total available memory capacity in MB for the given device."""
        try:
            if device.type == 'cuda' and torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                if device_count == 0:
                    return 0.0
                device_index = device.index if device.index is not None else torch.cuda.current_device()
                if device_index >= device_count:
                    return 0.0
                total_bytes = torch.cuda.get_device_properties(device).total_memory
                return total_bytes / (1024 ** 2)
            elif device.type == 'mps':
                if hasattr(torch.mps, 'recommended_max_memory'):
                    total_bytes = torch.mps.recommended_max_memory()
                    return total_bytes / (1024 ** 2)
                if psutil is not None:
                    return psutil.virtual_memory().total / (1024 ** 2)
                return 0.0
            elif device.type == 'cpu':
                if psutil is not None:
                    return psutil.virtual_memory().total / (1024 ** 2)
                return 0.0
            return 0.0
        except Exception as e:
            print(f"Warning: Failed to get total memory for {device}: {e}", file=sys.stderr)
            return 0.0

    def stop_cpu_tracking(self) -> None:
        """Stop CPU memory tracing if active."""
        if self._cpu_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()
            self._cpu_tracing = False


# Global memory tracker instance for convenience
_global_memory_tracker: Optional[MemoryTracker] = None


def get_memory_tracker() -> MemoryTracker:
    """Get the global memory tracker instance."""
    global _global_memory_tracker
    if _global_memory_tracker is None:
        _global_memory_tracker = MemoryTracker()
    return _global_memory_tracker
