import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from parth.train.convert_checkpoint import convert_checkpoint
from parth.train.local_checkpoint import LocalCheckpoints, read_checkpoint, valid_cursor
from parth.train.schedule import WSD
from parth.train.session import Session, train
from parth.train.throughput import Decoder


@unittest.skipUnless(find_spec("torch") and find_spec("jax"), "requires PyTorch and JAX")
class CheckpointConversionTest(unittest.TestCase):
    def test_grouped_attention_runs_on_both_backends_and_exports_kv_width(self):
        import jax
        import jax.numpy as jnp
        import torch

        from parth.train.cuda import CausalLM
        from parth.train.tpu import decoder_functions
        from scripts.export_hf import llama_state

        model = Decoder(vocab=16, width=16, layers=1, heads=4, kv_heads=2, intermediate=24, length=8)
        init, update, forward = decoder_functions(model)
        state = init(jax.random.key(17))
        self.assertEqual(sum(p.size for p in jax.tree.leaves(state[0])), model.parameters)
        self.assertEqual(forward(state[0], jnp.zeros((1, 8), dtype=jnp.int32)).shape, (1, 8, 16))
        replicated = jax.tree.map(lambda x: x[None], state)
        _, loss = jax.pmap(update, axis_name="replica", in_axes=(0, 0, None))(
            replicated, jnp.zeros((1, 1, 9), dtype=jnp.int32), jnp.float32(3e-4))
        self.assertTrue(np.isfinite(loss).all())
        network = CausalLM(model)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.float16):
            self.assertEqual(network(torch.zeros((1, 8), dtype=torch.long)).shape, (1, 8, 16))
        self.assertEqual(sum(p.numel() for p in network.parameters()), model.parameters)
        exported = llama_state(network.state_dict(), model)
        for projection, width in zip(("q", "k", "v"), model.qkv_widths, strict=True):
            self.assertEqual(exported[f"model.layers.0.self_attn.{projection}_proj.weight"].shape, (width, 16))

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

            migrated = root / "migrated"
            schedule = WSD(peak=0.002, warmup=4)
            convert_checkpoint(root / "cuda", migrated, batch_rows=8, schedule=schedule, checkpoint_run="test-tpu")
            initial, migrated_file = read_checkpoint(migrated)
            self.assertTrue(valid_cursor(initial))
            self.assertEqual((initial["step"], initial["row"], initial["row_offset"], initial["optimizer_step_offset"]),
                             (0, 2, 2, 1))
            self.assertEqual(initial["checkpoint_run"], "test-tpu")
            migrated_state = read_state(migrated_file, init, jax.random.key(17))
            for before, after in zip(jax.tree.leaves((params, first, second, count)),
                                     jax.tree.leaves(migrated_state), strict=True):
                np.testing.assert_array_equal(before, after)

            from parth.train.tpu import TpuDriver

            devices = jax.local_devices(backend="cpu")[:1]
            args = SimpleNamespace(seed=17, devices=1, batch_per_device=8, resume_from=None, deadline=float("inf"),
                                   max_steps=1, checkpoint_seconds=1800, backend="tpu", log_every=1,
                                   scratch=root, checkpoint_run="test-tpu")
            identity = {key: initial[key] for key in ("backend", "model", "batch_rows", "row_offset",
                                                      "optimizer_step_offset")}
            session = Session(model, WSD(**initial["schedule"]), identity, initial, migrated_file)
            driver = TpuDriver(args, session, devices)
            step = driver.step
            calls = []

            def record(lr_batch, lr):
                calls.append(lr)
                return step(lr_batch, lr)

            driver.step = record
            batch = np.arange(8 * 9, dtype=np.int32).reshape(8, 9) % model.vocab

            def training_batch(row, count):
                self.assertEqual((row, count), (2, 8))
                return batch

            output = root / "resumed"
            train(args, session, SimpleNamespace(rows=10, training_batch=training_batch), LocalCheckpoints(output),
                  driver)
            self.assertEqual(calls, [schedule.lr(2, 8)])
            resumed, resumed_file = read_checkpoint(output)
            self.assertTrue(valid_cursor(resumed))
            self.assertEqual((resumed["step"], resumed["row"]), (1, 10))
            self.assertEqual(read_state(resumed_file, init, jax.random.key(17))[-1].item(), 2)
            TpuDriver(args, Session(model, schedule, identity, resumed, resumed_file), devices)

    def test_schedule_rescales_warmup_and_decay_in_token_units(self):
        schedule = WSD(peak=0.001, warmup=40, decay_start=2001, decay_steps=102)
        migrated = schedule.pin_units(2)
        self.assertEqual(migrated.unit_rows, 2)
        self.assertAlmostEqual(migrated.lr(4012, 8), schedule.lr(2009))
        self.assertFalse(migrated.finished(4205, 8))
        self.assertTrue(migrated.finished(4206, 8))


class ScheduleBoundaryTest(unittest.TestCase):
    def test_saved_checkpoint_with_integral_float_milestones(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.npz"
            np.savez(state)
            target = root / "parth-checkpoint"
            LocalCheckpoints(target).save(
                "legacy", {"backend": "tpu", "step": 80, "row": 640, "loss": 3,
                           "schedule": {"peak": 0.001, "warmup": 25.0, "decay_start": 75.0, "decay_steps": 10.0}},
                state,
            )
            meta, _ = read_checkpoint(target)
            schedule = WSD(**meta["schedule"])
            self.assertEqual(schedule, WSD(0.001, 25, 75, 10))
            self.assertTrue(all(type(getattr(schedule, name)) is int
                                for name in ("warmup", "decay_start", "decay_steps")))
            self.assertFalse(schedule.finished(640, 8))

    def test_nonintegral_milestones_are_rejected(self):
        for field in ("warmup", "decay_start", "decay_steps"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                WSD(**dict({"warmup": 25, "decay_start": 75, "decay_steps": 10}, **{field: 2.5}))

    def test_sub_batch_decay_anchor_keeps_original_warmup_rate(self):
        schedule = WSD(peak=0.001, warmup=8, decay_start=1, decay_steps=16)
        migrated = schedule.pin_units(2)
        self.assertAlmostEqual(migrated.lr(2, 8), schedule.lr(4))

    def test_batch_crossing_decay_start_uses_decay_rate_at_endpoint(self):
        schedule = WSD(peak=0.001, warmup=0, decay_start=3, decay_steps=2)
        migrated = schedule.pin_units(2)
        self.assertAlmostEqual(migrated.lr(0, 8), 0.0005)
        self.assertEqual(migrated.lr(2, 8), 0)

    def test_exact_decay_end_is_finished_at_an_unaligned_cursor(self):
        schedule = WSD(peak=0.001, warmup=0, decay_start=1, decay_steps=7)
        migrated = schedule.pin_units(2)
        self.assertFalse(migrated.finished(15, 24))
        self.assertTrue(migrated.finished(16, 24))
