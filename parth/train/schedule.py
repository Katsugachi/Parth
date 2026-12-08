from dataclasses import dataclass, replace
from math import cos, isfinite, pi


@dataclass(frozen=True)
class WSD:
    peak: float = 3e-4
    warmup: int = 100
    decay_start: int | None = None
    decay_steps: int | None = None
    unit_rows: int | None = None
    decay_shape: str = "cosine"

    def __post_init__(self):
        for field in ("warmup", "decay_start", "decay_steps"):
            value = getattr(self, field)
            if isinstance(value, float) and value.is_integer():
                object.__setattr__(self, field, int(value))
        if not isfinite(self.peak) or self.peak <= 0 or type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("invalid warmup or peak learning rate")
        if self.unit_rows is not None and (type(self.unit_rows) is not int or self.unit_rows < 1):
            raise ValueError("invalid schedule unit size")
        if self.decay_shape not in ("cosine", "linear"):
            raise ValueError("invalid decay shape")
        if (self.decay_start is None) != (self.decay_steps is None):
            raise ValueError("decay start and length must be set together")
        if self.decay_start is not None and (type(self.decay_start) is not int or self.decay_start < 0
                                             or type(self.decay_steps) is not int or self.decay_steps < 1):
            raise ValueError("invalid decay start or length")

    def lr(self, completed, batch_rows=1):
        unit = self.unit_rows or batch_rows
        endpoint = completed + batch_rows
        start = self.decay_start * unit if self.decay_start is not None else None
        if start is None or endpoint <= start:
            return self._ramp(endpoint, unit)
        fraction = min(1, (endpoint - start) / (self.decay_steps * unit))
        decay = 1 - fraction if self.decay_shape == "linear" else (1 + cos(pi * fraction)) / 2
        return self._ramp(start or unit, unit) * decay

    def _ramp(self, row, unit):
        return self.peak * (min(1, row / (self.warmup * unit)) if self.warmup else 1)

    def begin_decay(self, completed, steps, batch_rows=1):
        if self.decay_start is not None:
            raise ValueError("this checkpoint already has a decay schedule")
        if self.unit_rows is None and completed % batch_rows == 0:
            return replace(self, decay_start=completed // batch_rows, decay_steps=steps)
        return replace(self, warmup=self.warmup * (self.unit_rows or batch_rows),
                       decay_start=completed, decay_steps=steps * batch_rows, unit_rows=1)

    def pin_units(self, batch_rows):
        return replace(self, unit_rows=batch_rows) if self.unit_rows is None else self

    def finished(self, completed, batch_rows=1):
        return (self.decay_start is not None
                and completed >= (self.decay_start + self.decay_steps) * (self.unit_rows or batch_rows))
