"""NVIDIA CUDA backend.

Same torch.cuda surface as ROCm (both report through the "cuda" namespace),
minus the gfx/CDNA specifics. The registry keeps ROCm ahead of CUDA in
autodetect priority: on an AMD box torch.version.hip is set and this class
reports unavailable, on an NVIDIA box it is the reverse -- they cannot both
claim the same torch.cuda.
"""

import torch

from backends.base import ComputeBackend


class CudaBackend(ComputeBackend):
    name = "cuda"

    def is_available(self) -> bool:
        # NVIDIA only: a ROCm build also reports torch.cuda.is_available(),
        # but sets torch.version.hip -- that combination belongs to the
        # ROCm backend.
        return torch.cuda.is_available() and torch.version.hip is None

    def get_device_count(self) -> int:
        if not self.is_available():
            return 0
        return torch.cuda.device_count()

    def get_device_properties(self, device_index: int):
        if not self.is_available():
            return None
        return torch.cuda.get_device_properties(device_index)

    def get_arch_tag(self, device_index: int) -> str | None:
        if not self.is_available():
            return None
        cap = torch.cuda.get_device_capability(device_index)
        if cap is not None:
            # "sm80", "sm89", "sm90" -- the spelling NVIDIA tooling uses.
            return f"sm{cap[0]}{cap[1]}"
        return None

    def recommended_dtype(self) -> str:
        return "bf16"

    def supports_fp8(self) -> bool:
        if not self.is_available():
            return False
        # Native fp8 compute starts at sm89 (Ada); Hopper (sm90) has the
        # full fp8 path. Everything older has no fp8 units.
        cap = torch.cuda.get_device_capability(0)
        if cap is None:
            return False
        return cap[0] > 8 or (cap[0] == 8 and cap[1] >= 9)

    def supports_flash_attn(self) -> bool:
        if not self.is_available():
            return False
        # flash-attn v2 requires Ampere (sm80) or newer.
        cap = torch.cuda.get_device_capability(0)
        if cap is None:
            return False
        return cap[0] >= 8

    def memory_info(self, device_index: int) -> dict:
        if not self.is_available():
            return {"allocated_bytes": 0, "total_bytes": 0}
        return {
            "allocated_bytes": torch.cuda.memory_allocated(device_index),
            "total_bytes": torch.cuda.get_device_properties(device_index).total_memory,
        }

    def synchronize(self, device_index: int | None = None) -> None:
        if self.is_available():
            torch.cuda.synchronize(device_index)

    def reset_peak_memory_stats(self, device_index: int | None = None) -> None:
        if self.is_available():
            torch.cuda.reset_peak_memory_stats(device_index)

    def max_memory_allocated(self, device_index: int | None = None) -> int:
        if self.is_available():
            return torch.cuda.max_memory_allocated(device_index)
        return 0

    def empty_cache(self) -> None:
        if self.is_available():
            torch.cuda.empty_cache()
