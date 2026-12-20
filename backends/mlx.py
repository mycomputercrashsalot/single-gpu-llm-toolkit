"""Apple MLX backend.

MLX is not PyTorch: there is no torch device string and the allocator APIs
are top-level `mx.*` functions (pre-0.32: `mx.metal.*`). Everything here
lazy-imports mlx so the module registers cleanly on machines without it
(Linux CI), and `is_available()` answers False there. Tools that hold a
`BackendDevice` with this backend must branch on `dev.name == "mlx"`
BEFORE touching `.torch_device` -- no torch device exists behind it.
"""

from backends.base import ComputeBackend


class MlxBackend(ComputeBackend):
    name = "mlx"

    def _mx(self):
        try:
            import mlx.core as mx
        except ImportError:
            return None
        return mx

    def _device_info(self) -> dict | None:
        """mx.device_info (0.32+) with the deprecated mx.metal spelling as
        the fallback for older builds."""
        mx = self._mx()
        if mx is None:
            return None
        try:
            return mx.device_info()
        except AttributeError:
            pass
        try:
            return mx.metal.device_info()
        except AttributeError:
            return None

    def is_available(self) -> bool:
        mx = self._mx()
        if mx is None:
            return False
        try:
            return mx.metal.is_available()
        except AttributeError:
            # mlx builds without metal (cpu-only) -- usable as a backend only
            # insofar as tools handle the cpu device; keep it simple and
            # report unavailable, cpu covers that case.
            return False

    def get_device_count(self) -> int:
        return 1 if self.is_available() else 0

    def get_device_properties(self, device_index: int):
        if not self.is_available():
            return None

        class _Props:
            # filled from device_info below
            name = "apple-gpu"
            total_memory = 0

        info = self._device_info() or {}
        props = _Props()
        props.name = info.get("device_name", props.name)
        # the recommended working set is the honest usable figure (the
        # physical size is wired-limited well below it); fall back to the
        # physical size if the recommendation is absent.
        props.total_memory = (info.get("max_recommended_working_set_size")
                              or info.get("memory_size") or 0)
        return props

    def get_arch_tag(self, device_index: int) -> str | None:
        info = self._device_info()
        if not info:
            return None
        return info.get("architecture")

    def recommended_dtype(self) -> str:
        # MLX community checkpoints ship float16; bfloat16 support exists but
        # fp16 is the tested-by-ecosystem default.
        return "fp16"

    def supports_fp8(self) -> bool:
        return False

    def supports_flash_attn(self) -> bool:
        # mlx has its own fused attention; the toolkit's flash-attn flag is
        # a torch-wheel concept.
        return False

    def memory_info(self, device_index: int) -> dict:
        mx = self._mx()
        if mx is None or not self.is_available():
            return {"allocated_bytes": 0, "total_bytes": 0}
        allocated = 0
        for getter in ("get_active_memory",):
            fn = getattr(mx, getter, None) or getattr(mx.metal, getter, None)
            if fn is not None:
                allocated = fn()
                break
        info = self._device_info() or {}
        total = (info.get("max_recommended_working_set_size")
                 or info.get("memory_size") or 0)
        return {"allocated_bytes": allocated, "total_bytes": total}

    def synchronize(self, device_index: int | None = None) -> None:
        mx = self._mx()
        if mx is None or not self.is_available():
            return
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        else:
            # older mlx: evaluating a trivial op flushes the command queue
            mx.eval(mx.zeros(0))

    def reset_peak_memory_stats(self, device_index: int | None = None) -> None:
        mx = self._mx()
        if mx is None or not self.is_available():
            return
        fn = getattr(mx, "reset_peak_memory", None)
        if fn is None:
            fn = getattr(mx.metal, "reset_peak_memory", None)
        if fn is not None:
            fn()

    def max_memory_allocated(self, device_index: int | None = None) -> int:
        mx = self._mx()
        if mx is None or not self.is_available():
            return 0
        fn = getattr(mx, "get_peak_memory", None)
        if fn is None:
            fn = getattr(mx.metal, "get_peak_memory", None)
        return fn() if fn is not None else 0

    def empty_cache(self) -> None:
        mx = self._mx()
        if mx is None or not self.is_available():
            return
        fn = getattr(mx, "clear_cache", None)
        if fn is None:
            fn = getattr(mx.metal, "clear_cache", None)
        if fn is not None:
            fn()
