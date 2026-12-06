import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from parth.data.shards import sha256_file
from parth.train.chat import chat_tokens, special_ids
from parth.train.cuda import CausalLM
from parth.train.local_checkpoint import LocalCheckpoints, read_checkpoint
from parth.train.throughput import Decoder


SYSTEM = "You are Parth, a helpful chat assistant."
FINAL_ANSWER = re.compile(
    r"(?:\banswer\s*(?:is|:|=)\s*|=\s*|^)([-+]?\d+)(?:\s*(?:[a-z]+\s+){0,2}[a-z]+)?[.!]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class Problem:
    prompt: str
    answer: int


def problem(a, b, kind):
    if kind == 0:
        prompt, answer = f"Start at {a}, then increase by {b}. What number do you reach?", a + b
    elif kind == 1:
        prompt, answer = f"A box holds {a} beads. You remove {b}. Count the remaining beads.", a - b
    elif kind == 2:
        prompt, answer = f"There are {a} rows with {b} chairs in each row. Count all the chairs.", a * b
    else:
        prompt, answer = f"Share {a * b} markers evenly among {b} groups. How many go into each group?", a
    return Problem(prompt + " Explain briefly and finish with Answer: <number>.", answer)


def training_problems(seed, count, matcher):
    candidates = [(a, b, kind) for a in range(2, 31) for b in range(2, 10) for kind in range(4)
                  if kind != 1 or b <= a]
    random.Random(seed).shuffle(candidates)
    selected = []
    for operands in candidates:
        item = problem(*operands)
        if not contains_overlap(matcher, item.prompt):
            selected.append(item)
            if len(selected) == count:
                return selected
    raise ValueError(f"requested {count} unique prompts, but only {len(selected)} passed decontamination")


def reward(reply, answer):
    lines = [line.strip().replace("**", "") for line in reply.splitlines() if line.strip()]
    match = FINAL_ANSWER.search(lines[-1]) if lines else None
    if match is None or int(match[1]) != answer:
        return 0.0
    tokens = words(reply)
    phrases = list(zip(*(tokens[i:] for i in range(4))))
    repetition = len(phrases) - len(set(phrases))
    return 1.0 - min(0.25, 0.005 * max(0, len(tokens) - 32) + 0.02 * repetition)


def group_advantages(scores):
    centered = scores - scores.mean()
    return centered / scores.std(unbiased=False).clamp_min(1e-5)


def distribution(logits, forbidden, temperature):
    logits = logits.float() / temperature
    logits[..., forbidden] = -torch.inf
    return logits.log_softmax(-1)


@torch.no_grad()
def rollout(model, prompt, *, group, max_new, special, temperature, generator):
    eos, pad = special["<|eos|>"], special["<|pad|>"]
    forbidden = [index for index in special.values() if index != eos]
    ids = prompt.expand(group, -1)
    live = torch.ones(group, device=prompt.device, dtype=torch.bool)
    masks = []
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(max_new):
            logp = distribution(model(ids, last_only=True)[:, -1], forbidden, temperature)
            token = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
            ids = torch.cat((ids, token.masked_fill(~live, pad)[:, None]), dim=1)
            masks.append(live)
            live = live & (token != eos)
            if not live.any():
                break
    return ids, torch.stack(masks, dim=1), forbidden


def selected_logp(model, ids, prefix, mask, forbidden, temperature):
    logits = model(ids[:, :-1])[:, prefix - 1:]
    fallback = next(index for index in range(logits.shape[-1]) if index not in forbidden)
    labels = ids[:, prefix:].masked_fill(~mask, fallback)
    return distribution(logits, forbidden, temperature).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def train(args):
    meta, path = read_checkpoint(args.checkpoint)
    if meta["backend"] != "cuda" or sha256_file(path) != meta["sha256"]:
        raise ValueError("expected a verified CUDA checkpoint")
    if sha256_file(args.tokenizer) != meta["data"]["tokenizer"] or args.output.exists():
        raise ValueError("tokenizer checksum mismatch or output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    special = special_ids(tokenizer)
    config = Decoder(**meta["model"])
    matcher, inventory = load_matcher(include_short_contexts=True)
    problems = training_problems(args.seed, args.steps, matcher)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model"]
    model, reference = (CausalLM(config).to("cuda").eval() for _ in range(2))
    model.load_state_dict(state)
    reference.load_state_dict(state)
    reference.requires_grad_(False)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    solved = updated = seen = 0
    for item in problems:
        prompt, _ = chat_tokens(tokenizer, [("system", SYSTEM), ("user", item.prompt)], generate=True)
        ids, mask, forbidden = rollout(
            model, torch.tensor([prompt], device="cuda"), group=args.group,
            max_new=min(args.max_new, config.length - len(prompt)), special=special,
            temperature=args.temperature, generator=generator,
        )
        responses = tokenizer.decode_batch(ids[:, len(prompt):].cpu().tolist(), skip_special_tokens=True)
        rewards = [reward(response, item.answer) for response in responses]
        seen += 1
        solved += sum(score > 0.0 for score in rewards)
        if max(rewards) > min(rewards):
            advantages = group_advantages(torch.tensor(rewards, device="cuda"))
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                baseline = selected_logp(reference, ids, len(prompt), mask, forbidden, args.temperature)
            with torch.autocast("cuda", dtype=torch.float16):
                logp = selected_logp(model, ids, len(prompt), mask, forbidden, args.temperature)
                ratio_log = (baseline - logp).clamp(-10, 10)
                kl = ratio_log.exp() - ratio_log - 1
                objective = ((-advantages[:, None] * logp + args.kl * kl) * mask).sum(1) / mask.sum(1)
                loss = objective.mean()
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            updated += scaler.get_scale() >= scale
        if seen % 10 == 0 or seen == args.steps:
            print(f"RL prompts={seen} updates={updated} correct={solved}/{seen * args.group}", flush=True)
    if updated == 0:
        raise RuntimeError(f"no policy updates after {seen} prompts")
    with TemporaryDirectory(dir=args.output.parent) as directory:
        state_path = Path(directory) / "state.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict()}, state_path)
        identity = {key: meta[key] for key in ("model", "data", "backend")}
        details = {"parent": meta["sha256"], "seed": args.seed, "prompts": seen, "group": args.group,
                   "correct": solved, "updates": updated, "lr": args.lr, "kl": args.kl,
                   "temperature": args.temperature, "max_new": args.max_new, "decontamination": inventory}
        LocalCheckpoints(args.output).save(args.run, dict(
            identity, step=updated, row=seen, loss=1 - solved / (seen * args.group), rl=details,
        ), state_path)


def main():
    parser = argparse.ArgumentParser(description="Single-T4 group-relative arithmetic policy optimization.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", default="parth-arithmetic-rl")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--lr", type=float, default=4e-6)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--kl", type=float, default=0.04)
    args = parser.parse_args()
    if (args.steps < 1 or args.group < 2 or args.max_new < 1
            or any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.temperature))
            or not math.isfinite(args.kl) or args.kl < 0):
        parser.error("invalid rollout budget or optimization settings")
    if not torch.cuda.is_available():
        parser.error("arithmetic RL requires CUDA")
    train(args)


if __name__ == "__main__":
    main()
