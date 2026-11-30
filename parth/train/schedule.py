from dataclasses import dataclass, replace
from math import cos, isfinite, pi


@dataclass(frozen=True)
class WSD:
    peak: float = 3e-4
    warmup: int | float = 100
    decay_start: int | float | None = None
    decay_steps: int | float | None = None

    def __post_init__(self):
        if not isfinite(self.peak) or self.peak <= 0 or not isfinite(self.warmup) or self.warmup < 0:
            raise ValueError("invalid warmup or peak learning rate")
        if (self.decay_start is None) != (self.decay_steps is None):
            raise ValueError("decay start and length must be set together")
        if self.decay_start is not None and (not isfinite(self.decay_start) or self.decay_start < 0
                                             or not isfinite(self.decay_steps) or self.decay_steps <= 0):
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

    def rescale(self, old_batch, new_batch):
        def position(value):
            return None if value is None else value * old_batch / new_batch

        return replace(self, warmup=position(self.warmup), decay_start=position(self.decay_start),
                       decay_steps=position(self.decay_steps))

    def finished(self, completed):
        return self.decay_start is not None and completed >= self.decay_start + self.decay_steps
