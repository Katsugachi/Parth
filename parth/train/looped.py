"""Looped (depth-recurrent) Parth decoder: a span of blocks reused several times with shared weights."""

from dataclasses import dataclass

from .cuda import CausalLM


@dataclass(frozen=True)
class Loop:
    start: int
    end: int
    passes: int

    def order(self, layers):
        if not 0 <= self.start < self.end <= layers or self.passes < 1:
            raise ValueError("invalid looped span or pass count")
        core = list(range(self.start, self.end))
        return list(range(self.start)) + core * self.passes + list(range(self.end, layers))


class LoopedCausalLM(CausalLM):
    def __init__(self, model, loop):
        super().__init__(model)
        self.order = loop.order(model.layers)

    def stack(self):
        return [self.blocks[index] for index in self.order]


def unrolled_state(state, order):
    """Map a looped state dict onto a plain CausalLM with one block per executed layer."""
    result = {key: value for key, value in state.items() if not key.startswith("blocks.")}
    for target, source in enumerate(order):
        prefix = f"blocks.{source}."
        for key, value in state.items():
            if key.startswith(prefix):
                result[f"blocks.{target}.{key[len(prefix):]}"] = value
    return result
