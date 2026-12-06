import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from parth.data.shards import sha256_file
from parth.train.cuda import CausalLM
from parth.train.local_checkpoint import LocalCheckpoints, read_checkpoint
from parth.train.throughput import Decoder


PROSE = (
    "When a bicycle tire loses pressure, the ride becomes harder. Use a pump to bring it back to the recommended pressure.",
    "A library catalogue lists the books in a collection. Readers can search by title, author, or subject.",
    "Moss often grows in damp places. It can cover rocks, garden walls, and the trunks of trees.",
    "A good travel plan leaves time for delays. Check the weather before deciding what to pack.",
    "To water a plant, pour slowly and let the soil absorb the water. Empty excess water from the saucer.",
    "The baker sets out the ingredients before mixing the dough. This makes it easier to follow each step.",
)


def probe_cases(seed, count, start):
    rng = random.Random(seed)
    for _ in range(count):
        units, groups, used = rng.randrange(start, start + 18), rng.randrange(3, 10), rng.randrange(5, 19)
        answer = units * groups - used
        prompt = f"A workshop packs {groups} trays of {units} bolts and uses {used} bolts. Bolts remaining:"
        options = (answer, answer + used, answer - groups, answer + units)
        yield prompt, tuple(f" {option}" for option in options)


def targeted_keys(layers, depth):
    return tuple(f"blocks.{layer}.{matrix}.weight"
                 for layer in range(max(0, layers - depth), layers) for matrix in ("gate_up", "down"))


def edit_network(model, original, direction, layers, depth, scale):
    keys = targeted_keys(layers, depth)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for key in targeted_keys(layers, layers):
            parameters[key].copy_(torch.lerp(original[key], direction[key], scale) if key in keys else original[key])
    return keys


def encode_probes(tokenizer, seed, start):
    choices = []
    for prompt, endings in probe_cases(seed, 36, start):
        context = tokenizer.encode(prompt, add_special_tokens=False).ids
        continuations = [tokenizer.encode(s, add_special_tokens=False).ids for s in endings]
        choices.extend((context + cont, len(context) - 1) for cont in continuations)
    return choices


@torch.inference_mode()
def score(model, rows, device):
    result = []
    with torch.autocast(device.type, dtype=torch.float16):
        for chunk in range(0, len(rows), 16):
            batch = rows[chunk:chunk + 16]
            length = max(len(tokens) for tokens, _ in batch)
            ids = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            targets = torch.full((len(batch), length - 1), -100, dtype=torch.long, device=device)
            for row, (tokens, skip) in enumerate(batch):
                ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
                targets[row, skip:len(tokens) - 1] = ids[row, skip + 1:len(tokens)]
            logits = model(ids[:, :-1])
            losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
            result.extend((-losses.sum(1) / (targets != -100).sum(1)).tolist())
    return result


def assess(model, probes, prose, device):
    raw = score(model, probes, device)
    groups = [raw[i:i + 4] for i in range(0, len(raw), 4)]
    margins = [row[0] - max(row[1:]) for row in groups]
    prose_scores = score(model, prose, device)
    return {"math_accuracy": sum(value > 0.0 for value in margins) / len(margins),
            "math_margin": sum(margins) / len(margins),
            "prose_logp": sum(prose_scores) / len(prose_scores)}


def load(directory):
    meta, path = read_checkpoint(directory)
    if meta["backend"] != "cuda" or sha256_file(path) != meta["sha256"]:
        raise ValueError("expected a verified CUDA checkpoint")
    return meta, torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model"]


def run(args):
    meta, origin = load(args.sft)
    rl, direction = load(args.rl)
    if (rl.get("rl", {}).get("parent") != meta["sha256"] or rl["model"] != meta["model"]
            or sha256_file(args.tokenizer) != meta["data"]["tokenizer"] or args.output.exists()):
        raise ValueError("expected the RL checkpoint's SFT parent, pinned tokenizer and unused output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = Decoder(**meta["model"])
    device = torch.device("cuda")
    network = CausalLM(model).to(device).eval()
    network.load_state_dict(origin)
    keys = targeted_keys(model.layers, model.layers)
    origin = {key: origin[key].to(device) for key in keys}
    direction = {key: direction[key].to(device) for key in keys}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    dev = encode_probes(tokenizer, 125, 16)
    holdout = encode_probes(tokenizer, 513, 35)
    prose = [(tokenizer.encode(text).ids, 0) for text in PROSE]
    baseline = assess(network, dev, prose[:3], device)
    held_baseline = assess(network, holdout, prose[3:], device)
    print(f"EDIT baseline dev={baseline} heldout={held_baseline}", flush=True)
    candidates = []
    for depth in (4, 8):
        for scale in (0.5, 1.0, 1.5):
            edit_network(network, origin, direction, model.layers, depth, scale)
            metrics = assess(network, dev, prose[:3], device)
            print(f"EDIT depth={depth} scale={scale:.1f} dev={metrics}", flush=True)
            candidates.append((metrics["prose_logp"] >= baseline["prose_logp"] - 0.015,
                               metrics["math_margin"], depth, scale, metrics))
    prose_ok, _, depth, scale, dev_metrics = max(candidates)
    edit_network(network, origin, direction, model.layers, depth, scale)
    held = assess(network, holdout, prose[3:], device)
    print(f"EDIT selected depth={depth} scale={scale:.1f} heldout={held}", flush=True)
    details = dict(sft=meta["sha256"], rl=rl["sha256"], depth=depth, scale=scale, prose_ok=prose_ok,
                   dev=dev_metrics, dev_baseline=baseline, heldout=held, heldout_baseline=held_baseline)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        path = Path(directory) / "edited.pt"
        torch.save({"model": network.state_dict()}, path)
        identity = {key: meta[key] for key in ("model", "data", "backend")}
        LocalCheckpoints(args.output).save("parth-arithmetic-edit", dict(
            identity, step=1, row=1, loss=-held["prose_logp"], edit=details,
        ), path)


def main():
    parser = argparse.ArgumentParser(description="Edit only late FFN weights along an SFT-to-RL arithmetic direction.")
    parser.add_argument("sft", type=Path)
    parser.add_argument("rl", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("weight-edit probes require CUDA")
    run(args)


if __name__ == "__main__":
    main()
