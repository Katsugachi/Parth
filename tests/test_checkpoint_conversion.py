import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from parth.train.convert_checkpoint import convert_checkpoint
from parth.train.local_checkpoint import LocalCheckpoints, read_checkpoint
from parth.train.schedule import WSD
from parth.train.throughput import Decoder


@unittest.skipUnless(find_spec("torch") and find_spec("jax"), "requires PyTorch and JAX")
class CheckpointConversionTest(unittest.TestCase):
    def test_native_optimizers_can_read_converted_checkpoints(self):
        import jax
        import torch

        from parth.train.cuda import CausalLM
        from parth.train.tpu import decoder_functions, read_state

        model = Decoder(vocab=16, width=8, layers=2, heads=2, intermediate=12, length=8)
        network = CausalLM(model)
        optimizer = torch.optim.AdamW(network.parameters(), lr=3e-6, fused=True)
        generator = torch.Generator().manual_seed(17)
        for parameter in network.parameters():
            parameter.grad = torch.rand(parameter.shape, generator=generator)
        optimizer.step()
        scaler = {"scale": 256.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                  "growth_interval": 2000, "_growth_tracker": 42}
        original = {"model": network.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "state.pt"
            torch.save(original, file)
            meta = dict(backend="cuda", model=asdict(model), step=1, row=2, batch_rows=2,
                        loss=3.0, schedule=asdict(WSD()), seed=17, data={"runs": ["example"]})
            LocalCheckpoints(root / "cuda").save("test", meta, file)
            convert_checkpoint(root / "cuda", root / "tpu")
            tpu_meta, tpu_file = read_checkpoint(root / "tpu")
            self.assertEqual({key: tpu_meta[key] for key in meta}, dict(meta, backend="tpu"))
            init, _, _ = decoder_functions(model)
            params, first, second, count = read_state(tpu_file, init, jax.random.key(17))
            self.assertEqual(count.item(), 1)
            name = "blocks.1.qkv.weight"
            index = list(original["model"]).index(name)
            for array, tensor in ((params[1][1][0], original["model"][name]),
                                  (first[1][1][0], original["optimizer"]["state"][index]["exp_avg"]),
                                  (second[1][1][0], original["optimizer"]["state"][index]["exp_avg_sq"])):
                np.testing.assert_array_equal(array, tensor.numpy().T)

            convert_checkpoint(root / "tpu", root / "cuda-roundtrip")
            cuda_meta, cuda_file = read_checkpoint(root / "cuda-roundtrip")
            self.assertEqual({key: cuda_meta[key] for key in meta}, meta)
            roundtrip = torch.load(cuda_file, weights_only=True)
            torch.testing.assert_close(roundtrip, original, rtol=0, atol=0)
            network.load_state_dict(roundtrip["model"])
            optimizer.load_state_dict(roundtrip["optimizer"])

            native = root / "native.npz"
            np.savez(native, *jax.tree.leaves((params, first, second, count)))
            LocalCheckpoints(root / "native").save("test", tpu_meta, native)
            convert_checkpoint(root / "native", root / "cuda-from-native")
            _, cuda_native = read_checkpoint(root / "cuda-from-native")
            restored = torch.load(cuda_native, weights_only=True)
            torch.testing.assert_close(restored["model"], original["model"], rtol=0, atol=0)
            torch.testing.assert_close(restored["optimizer"]["state"], original["optimizer"]["state"],
                                       rtol=0, atol=0)
            self.assertEqual(restored["scaler"]["scale"], 128.0)
            self.assertEqual(restored["optimizer"]["param_groups"][0]["lr"], WSD().lr(0))
            optimizer.load_state_dict(restored["optimizer"])

            convert_checkpoint(root / "cuda-from-native", root / "tpu-roundtrip")
            _, tpu_roundtrip = read_checkpoint(root / "tpu-roundtrip")
            with np.load(native, allow_pickle=False) as before, np.load(tpu_roundtrip, allow_pickle=False) as after:
                for key in before.files:
                    np.testing.assert_array_equal(before[key], after[key])

            nested = root / "new" / "nested" / "parth-checkpoint"
            convert_checkpoint(root / "cuda", nested)
            nested_meta, nested_state = read_checkpoint(nested)
            self.assertEqual(nested_meta["sha256"], tpu_meta["sha256"])
            self.assertTrue(nested_state.is_file())
