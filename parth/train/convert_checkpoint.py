"""Convert local Parth checkpoints between the CUDA and TPU trainers."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from parth.data.shards import sha256_file

from .local_checkpoint import LocalCheckpoints, read_checkpoint, valid_cursor
from .schedule import WSD
from .throughput import Decoder


def layout(model):
    h, f = model.width, model.intermediate
    yield "embed.weight", (model.vocab, h), False
    for i in range(model.layers):
        for name, shape in (("qkv", (h, sum(model.qkv_widths))), ("out", (h, h)), ("gate_up", (h, 2 * f)),
                            ("down", (f, h)), ("attn_norm", (h,)), ("ffn_norm", (h,))):
            yield f"blocks.{i}.{name}.weight", shape, len(shape) == 2
    yield "final_norm.weight", (h,), False


def cuda_order(model):
    yield "embed.weight"
    for i in range(model.layers):
        for name in ("attn_norm", "ffn_norm", "qkv", "out", "gate_up", "down"):
            yield f"blocks.{i}.{name}.weight"
    yield "final_norm.weight"


def cuda_to_tpu(source, destination, model, step):
    import torch

    state = torch.load(source, map_location="cpu", weights_only=True)
    optimizer = state["optimizer"]
    group, = optimizer["param_groups"]
    if (tuple(group["betas"]) != (0.9, 0.999) or group["eps"] != 1e-8 or group["weight_decay"] != 0.01
            or group["amsgrad"] or group["maximize"] or not group.get("decoupled_weight_decay", True)):
        raise ValueError("expected the Parth AdamW configuration")
    order = list(cuda_order(model))
    if (set(state["model"]) != set(order) or len(group["params"]) != len(order)
            or set(group["params"]) != set(optimizer["state"])):
        raise ValueError("CUDA checkpoint does not match the Parth parameter layout")
    moments = dict(zip(order, (optimizer["state"][i] for i in group["params"])))
    steps = {m["step"].item() for m in moments.values()}
    if steps != {step} or not 0 < step <= np.iinfo(np.int32).max:
        raise ValueError("CUDA optimizer count does not match the checkpoint step")

    arrays = []
    for field in (None, "exp_avg", "exp_avg_sq"):
        for name, shape, transpose in layout(model):
            value = (moments[name][field] if field else state["model"][name]).numpy()
            value = value.T if transpose else value
            if value.shape != shape or value.dtype != np.float32:
                raise ValueError(f"invalid CUDA checkpoint tensor: {name}")
            arrays.append(value)
    arrays.append(np.int32(step))
    metadata = json.dumps({"group": group, "scaler": state["scaler"]})
    np.savez(destination, *arrays, cuda_metadata=np.asarray(metadata))


def tpu_to_cuda(source, destination, model, step, lr):
    import torch

    specs = list(layout(model))
    order = list(cuda_order(model))
    with np.load(source, allow_pickle=False) as archive:
        state = []
        for i in range(3):
            tensors = {}
            for j, (name, shape, transpose) in enumerate(specs):
                value = archive[f"arr_{i * len(specs) + j}"]
                if value.shape != shape or value.dtype != np.float32:
                    raise ValueError(f"invalid TPU checkpoint tensor: {name}")
                tensors[name] = torch.from_numpy((value.T if transpose else value).copy())
            state.append(tensors)
        count = archive[f"arr_{3 * len(specs)}"]
        if count.shape or count.dtype != np.int32 or count.item() != step or int(np.float32(step)) != step:
            raise ValueError("TPU optimizer count cannot be represented as the checkpoint's CUDA step")
        metadata = json.loads(archive["cuda_metadata"].item()) if "cuda_metadata" in archive else None

    if metadata is None:
        groups = torch.optim.AdamW([torch.empty(1)], lr=lr, fused=True).state_dict()["param_groups"]
        group = dict(groups[0], params=list(range(len(order))))
        scaler = {"scale": 128.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                  "growth_interval": 2000, "_growth_tracker": 0}
    else:
        group, scaler = metadata["group"], metadata["scaler"]
        group["betas"] = tuple(group["betas"])
    params, first, second = state
    optimizer = {
        "state": {i: {"step": torch.tensor(step, dtype=torch.float32),
                      "exp_avg": first[name], "exp_avg_sq": second[name]}
                  for i, name in zip(group["params"], order, strict=True)},
        "param_groups": [group],
    }
    torch.save({"model": {name: params[name] for name in order}, "optimizer": optimizer, "scaler": scaler},
               destination)


def convert_checkpoint(source, destination, *, batch_rows=None, schedule=None, checkpoint_run=None):
    if destination.exists():
        raise ValueError(f"destination already exists: {destination}")
    meta, file = read_checkpoint(source)
    if sha256_file(file) != meta["sha256"]:
        raise ValueError("source checkpoint checksum mismatch")
    model = Decoder(**meta["model"])
    if not valid_cursor(meta):
        raise ValueError("invalid checkpoint data cursor")
    optimizer_step = meta["step"] + meta.get("optimizer_step_offset", 0)
    old_batch = meta["batch_rows"]
    if batch_rows is not None:
        if meta["backend"] != "cuda" or batch_rows <= old_batch or batch_rows % 8:
            raise ValueError("migration requires CUDA input and a larger global batch divisible by 8")
        step, offset = divmod(meta["row"], batch_rows)
        meta.update(batch_rows=batch_rows, step=step, row_offset=offset,
                    optimizer_step_offset=optimizer_step - step,
                    schedule=asdict(schedule.pin_units(batch_rows) if schedule else
                                    WSD(**meta["schedule"]).pin_units(old_batch)))
    elif schedule is not None:
        raise ValueError("a replacement schedule requires --batch-rows")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        output = Path(directory)
        if meta["backend"] == "cuda":
            state = output / "converted.npz"
            cuda_to_tpu(file, state, model, optimizer_step)
            meta["backend"] = "tpu"
        else:
            state = output / "converted.pt"
            tpu_to_cuda(file, state, model, optimizer_step,
                        WSD(**meta["schedule"]).lr(meta["row"] - old_batch, old_batch))
            meta["backend"] = "cuda"
        LocalCheckpoints(destination).save(checkpoint_run or meta["checkpoint_run"], meta, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local checkpoint directory")
    parser.add_argument("destination", type=Path, help="New local checkpoint directory")
    parser.add_argument("--batch-rows", type=int, help="Larger global batch for TPU v5e-8 migration")
    parser.add_argument("--schedule", type=Path, help="WSD JSON in destination-batch steps")
    parser.add_argument("--checkpoint-run", help="Name for the converted checkpoint run")
    args = parser.parse_args()
    schedule = WSD(**json.loads(args.schedule.read_text())) if args.schedule else None
    convert_checkpoint(args.source, args.destination, batch_rows=args.batch_rows, schedule=schedule,
                       checkpoint_run=args.checkpoint_run)


if __name__ == "__main__":
    main()
