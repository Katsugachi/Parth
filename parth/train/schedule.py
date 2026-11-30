from dataclasses import dataclass, replace
from math import cos, isfinite, pi


@dataclass(frozen=True)
class WSD:
    peak: float = 3e-4
    warmup: int = 100
    decay_start: int | None = None
    decay_steps: int | None = None

    def __post_init__(self):
        if not isfinite(self.peak) or self.peak <= 0 or self.warmup < 0:
            raise ValueError("invalid warmup or peak learning rate")
        if (self.decay_start is None) != (self.decay_steps is None):
            raise ValueError("decay start and length must be set together")
        if self.decay_start is not None and (self.decay_start < 0 or self.decay_steps < 1):
            raise ValueError("invalid decay start or length")

    def lr(self, completed):
        if self.decay_start is None or completed < self.decay_start:
            return self._ramp(completed + 1)
        fraction = min(1, (completed - self.decay_start + 1) / self.decay_steps)
        return self._ramp(max(1, self.decay_start)) * (1 + cos(pi * fraction)) / 2

    def _ramp(self, step):
        return self.peak * (min(1, step / self.warmup) if self.warmup else 1)

    def begin_decay(self, completed, steps):
        if self.decay_start is not None:
            raise ValueError("this checkpoint already has a decay schedule")
        return replace(self, decay_start=completed, decay_steps=steps)

    def finished(self, completed):
        return self.decay_start is not None and completed >= self.decay_start + self.decay_steps
