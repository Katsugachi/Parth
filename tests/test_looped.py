import unittest

import torch

from parth.train.looped import Loop, LoopedCausalLM, unrolled_state
from parth.train.throughput import Decoder


class LoopedTest(unittest.TestCase):
    def test_order_repeats_only_the_core_span(self):
        self.assertEqual(Loop(1, 3, 3).order(4), [0, 1, 2, 1, 2, 1, 2, 3])
        for bad in (Loop(0, 5, 2), Loop(2, 2, 2), Loop(0, 2, 0)):
            with self.assertRaises(ValueError):
                bad.order(4)

    def test_single_pass_matches_plain_and_unrolled_export_matches_loop(self):
        from parth.train.cuda import CausalLM

        model = Decoder(vocab=64, width=32, layers=4, heads=2, intermediate=48, length=16)
        loop = Loop(1, 3, 2)
        torch.manual_seed(0)
        looped = LoopedCausalLM(model, loop)
        self.assertEqual(sum(p.numel() for p in looped.parameters()), model.parameters)
        plain = CausalLM(model)
        plain.load_state_dict(looped.state_dict())
        unrolled = CausalLM(Decoder(vocab=64, width=32, layers=6, heads=2, intermediate=48, length=16))
        unrolled.load_state_dict(unrolled_state(looped.state_dict(), looped.order), strict=True)
        data = torch.randint(0, 64, (2, 16))
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.float16):
            torch.testing.assert_close(looped(data), unrolled(data))
            looped.order = list(range(model.layers))
            torch.testing.assert_close(looped(data), plain(data))


if __name__ == "__main__":
    unittest.main()
