from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class GPUSample:
    """A single GPU resource monitoring sample."""

    # Sample information
    timestamp: str
    gpu_index: int

    # Sweep round that produced this sample, when running a matrix
    round_index: int | None = None

    # GPU memory metrics
    memory_total_mib: int | None = None
    memory_used_mib: int | None = None
    memory_free_mib: int | None = None

    # GPU utilization metrics
    utilization_pct: int | None = None

    # Temperature and power
    temperature_c: int | None = None
    power_w: float | None = None

    # Clock frequency
    graphics_clock_mhz: int | None = None
    memory_clock_mhz: int | None = None

    @property
    def memory_usage_pct(self) -> float | None:
        """Calculate GPU memory usage percentage."""

        used = self.memory_used_mib
        total = self.memory_total_mib

        if used is None or total is None or total <= 0:
            return None

        return used / total * 100