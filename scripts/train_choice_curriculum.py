"""Build two fresh choice-ranking curricula and train one local T4 pass at a time."""

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from parth.train.chat import chat_tokens
from scripts.manual_chat import PROMPTS
from scripts.train_choice_pilot import encode, examples, fit, validate
from scripts.train_numerical_transfer import BATCH_SIZE, LR, batch_tokens, compare

SOURCES = {
    "social_i_qa": ("537a2ec8ec565adc0b70b70752893e59e024df26", 7000),
    "cosmos_qa": ("ed50fe83db62b355759053b1cd5eef344ee371e0", 7000),
    "quartz": ("b041d210150e802ed192b3b84037c3a9c4542fc9", 750),
}
REPLAY = 4000
DEV = 128
SEED = 43
QASC = "1da6b05db6d6eb37ec563e74d7d091946b4e4b84"
HELPFUL = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
RACE = "2fec9fd81f1dc971569a9b729c43f2f0e6436637"
WIQA = "762ae337e9418a7d8f0de6686f5a8bc2f379d0cc"
TURN = re.compile(r"\n\n(Human|Assistant):")


def fresh_examples(name, revision):
    path = hf_hub_download(f"allenai/{name}", "default/train/0000.parquet", revision=revision,
                           repo_type="dataset", token=False)
    for batch in pq.ParquetFile(path).iter_batches():
        for row in batch.to_pylist():
            if name == "social_i_qa":
                context, options, label = row["context"], [row["answer" + k] for k in "ABC"], int(row["label"]) - 1
            elif name == "cosmos_qa":
                context, options, label = row["context"], [row[f"answer{i}"] for i in range(4)], row["label"]
            else:
                context, options = row["para"], row["choices"]["text"]
                label = row["choices"]["label"].index(row["answerKey"])
            prompt = f"{context.strip()}\nQuestion: {row['question'].strip()}\nAnswer:"
            yield context, prompt, options, label


def group_key(text):
    return " ".join(words(text))


def holdout(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5 == 0


def accepted(tokenizer, matcher, candidates, seen):
    for context, prompt, choices, gold in candidates:
        key = group_key(prompt)
        if not key or key in seen or not 0 <= gold < len(choices) or not all(c.strip() for c in choices):
            continue
        if any(contains_overlap(matcher, text) for text in (prompt, *choices, *(f"{prompt} {c}" for c in choices))):
            continue
        item = encode(tokenizer, prompt, choices, gold, 256)
        if item is not None:
            seen.add(key)
            yield holdout(group_key(context)), item


def split_fresh(rows, count):
    train, dev = [], []
    for held_out, item in rows:
        target, cap = (dev, DEV) if held_out else (train, 2 * count)
        if len(target) < cap:
            target.append(item)
        if len(train) == 2 * count and len(dev) == DEV:
            return train[:count], train[count:], dev
    raise ValueError(f"insufficient filtered fresh data: {len(train)} train and {len(dev)} dev")


def prepare(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    matcher, inventory = load_matcher(include_short_contexts=True)
    rng = random.Random(SEED)
    first, second, dev, seen = [], [], {}, set()
    for name, (revision, count) in SOURCES.items():
        candidates = list(fresh_examples(name, revision))
        rng.shuffle(candidates)
        a, b, dev[name] = split_fresh(accepted(tokenizer, matcher, candidates, seen), count)
        first.extend(a)
        second.extend(b)

    replay = list(examples("sciq", 17))
    random.Random(17).shuffle(replay)
    replay_rows = ((p, p, opts, gold) for p, opts, gold in replay)
    science_dev, science = [], []
    for held_out, item in accepted(tokenizer, matcher, replay_rows, seen):
        target, cap = (science_dev, DEV) if held_out else (science, REPLAY)
        if len(target) < cap:
            target.append(item)
        if len(science) == REPLAY and len(science_dev) == DEV:
            break
    if len(science) != REPLAY or len(science_dev) != DEV:
        raise ValueError("insufficient filtered SciQ replay")
    dev["sciq"] = science_dev
    math_data = json.loads(args.math_choices.read_text())
    if math_data["excluded"] != inventory:
        raise ValueError("numerical replay used a different overlap filter")
    dev.update(math_data["dev"])
    for rows in (first, second):
        rows.extend(science)
        rows.extend(math_data["train"])
        rng.shuffle(rows)
    args.output.mkdir()
    for name, rows in (("first", first), ("second", second)):
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(dict(train=rows, dev=dev, excluded=inventory, sources=SOURCES),
                                   separators=(",", ":")))
        print(f"{path}: {len(rows)} examples sha256={hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


def helpful_examples(tokenizer, matcher, rng):
    path = hf_hub_download("Anthropic/hh-rlhf", "helpful-base/train.jsonl.gz",
                           revision=HELPFUL, repo_type="dataset", token=False)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        candidates = [json.loads(line) for line in stream]
    rng.shuffle(candidates)
    reserved = {group_key(prompt) for prompt in PROMPTS}
    seen = set()
    for record in candidates:
        chosen, rejected = (TURN.split(record[name]) for name in ("chosen", "rejected"))
        if (len(chosen) != 5 or len(rejected) != 5 or chosen[:4] != rejected[:4]
                or chosen[1:4:2] != ["Human", "Assistant"]):
            continue
        prompt, right, wrong = chosen[2].strip(), chosen[-1].strip(), rejected[-1].strip()
        key = group_key(prompt)
        if (not key or key in seen or key in reserved or not right or not wrong or right == wrong
                or any(contains_overlap(matcher, s) for s in (prompt, right, wrong, f"{prompt} {right}",
                                                              f"{prompt} {wrong}"))):
            continue
        messages = [("system", "You are Parth, a helpful chat assistant."), ("user", prompt)]
        try:
            prefix, _ = chat_tokens(tokenizer, messages, generate=True)
            rows = [chat_tokens(tokenizer, [*messages, ("assistant", text)])[0] for text in (right, wrong)]
        except ValueError:
            continue
        if rows[0] == rows[1] or max(map(len, rows)) > 160:
            continue
        seen.add(key)
        ordered = [(rows[0], len(right), 1), (rows[1], len(wrong), 0)]
        rng.shuffle(ordered)
        tokens, lengths, labels = zip(*ordered)
        yield holdout(key), (tokens, len(prefix), lengths, labels.index(1))


def take_split(rows, count):
    train, dev = [], []
    for held_out, item in rows:
        target, cap = (dev, DEV) if held_out else (train, count)
        if len(target) < cap:
            target.append(item)
        if len(train) == count and len(dev) == DEV:
            return train, dev
    raise ValueError(f"insufficient filtered data: {len(train)} train and {len(dev)} dev")


def reject_input_output_collision(output, inputs):
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError("output must not overwrite an input curriculum")


def prepare_followup(args):
    reject_input_output_collision(args.output, (args.replay,))
    base = json.loads(args.replay.read_text())
    rng = random.Random(SEED + 1)
    matcher, inventory = load_matcher(include_short_contexts=True)
    if base["excluded"] != inventory:
        raise ValueError("follow-up replay used a different overlap filter")
    hf_tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    path = hf_hub_download("allenai/qasc", "default/train/0000.parquet", revision=QASC,
                           repo_type="dataset", token=False)
    candidates = []
    for row in pq.read_table(path).to_pylist():
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        candidates.append((prompt, prompt, row["choices"]["text"], row["choices"]["label"].index(row["answerKey"])))
    rng.shuffle(candidates)
    science, science_dev = take_split(accepted(hf_tokenizer, matcher, candidates, set()), 4500)
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    chat, chat_dev = take_split(helpful_examples(tokenizer, matcher, rng), 4500)
    replay = rng.sample(base["train"], 9000)
    train = science + chat + replay
    rng.shuffle(train)
    dev = dict(base["dev"], qasc=science_dev, helpful=chat_dev)
    payload = dict(train=train, dev=dev, excluded=inventory,
                   sources=dict(replay=hashlib.sha256(args.replay.read_bytes()).hexdigest(),
                                qasc=QASC, helpful_base=HELPFUL))
    encoded = json.dumps(payload, separators=(",", ":")).encode()
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(train)} examples sha256={hashlib.sha256(encoded).hexdigest()}", flush=True)


def race_examples(parquet):
    for batch in parquet.iter_batches():
        for row in batch.to_pylist():
            article = row["article"].strip()
            prompt = f"{article}\nQuestion: {row['question'].strip()}\nAnswer:"
            yield article, prompt, row["options"], "ABCD".index(row["answer"])


def wiqa_examples(parquet):
    for batch in parquet.iter_batches():
        for row in batch.to_pylist():
            steps = "\n".join(step.strip() for step in row["question_para_step"] if step.strip())
            prompt = f"{steps}\nQuestion: {row['question_stem'].strip()}\nAnswer:"
            yield steps, prompt, row["choices"]["text"], row["choices"]["label"].index(row["answer_label_as_choice"])


def prepare_passage(args, name, repo, file, revision, rows):
    reject_input_output_collision(args.output, (args.replay,))
    replay_raw = args.replay.read_bytes()
    base = json.loads(replay_raw)
    rng = random.Random(SEED + 2)
    matcher, inventory = load_matcher(include_short_contexts=True)
    if base["excluded"] != inventory:
        raise ValueError(f"{name} replay used a different overlap filter")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    path = hf_hub_download(repo, file, revision=revision, repo_type="dataset", token=False)
    candidates = list(rows(pq.ParquetFile(path)))
    rng.shuffle(candidates)
    reading, reading_dev = take_split(accepted(tokenizer, matcher, candidates, set()), 10000)
    train = reading + rng.sample(base["train"], 6000)
    rng.shuffle(train)
    dev = dict(base["dev"], **{name: reading_dev})
    sources = {"replay": hashlib.sha256(replay_raw).hexdigest(), name: revision}
    encoded = json.dumps(dict(train=train, dev=dev, excluded=inventory, sources=sources),
                         separators=(",", ":")).encode()
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(train)} examples sha256={hashlib.sha256(encoded).hexdigest()}", flush=True)


def prepare_reading(args):
    prepare_passage(args, "race", "ehovy/race", "all/train-00000-of-00001.parquet", RACE, race_examples)


def prepare_procedure(args):
    prepare_passage(args, "wiqa", "allenai/wiqa", "default/train/0000.parquet", WIQA, wiqa_examples)


def item_prefix(item):
    options, start, _, _ = item
    return tuple(options[0][:start])


def combine_curricula(curricula, assistant_rows, rng, assistant_count):
    inventory = curricula[0]["excluded"]
    dev = {}
    for data in curricula:
        if data["excluded"] != inventory:
            raise ValueError("combined curricula used different overlap filters")
        for name, items in data["dev"].items():
            if dev.setdefault(name, items) != items:
                raise ValueError(f"conflicting dev splits for {name}")

    dev_prefixes = {item_prefix(item) for items in dev.values() for item in items}
    seen = set(dev_prefixes)
    train = []
    for data in curricula:
        for item in data["train"]:
            key = item_prefix(item)
            if key not in seen:
                seen.add(key)
                train.append(item)
    assistant = []
    assistant_seen = set(dev_prefixes)
    for held_out, item in assistant_rows:
        key = item_prefix(item)
        if held_out or key in assistant_seen:
            continue
        assistant_seen.add(key)
        options, start, lengths, gold = item
        assistant.append(([options[gold]], start, [lengths[gold]], 0))
    rng.shuffle(assistant)
    if len(assistant) < assistant_count:
        raise ValueError(f"insufficient assistant replay: {len(assistant)} clean examples")
    train.extend(assistant[:assistant_count])
    rng.shuffle(train)
    return dict(train=train, dev=dev, excluded=inventory)


def prepare_combined(args):
    reject_input_output_collision(args.output, args.curricula)
    rng = random.Random(SEED + 3)
    inputs = [path.read_bytes() for path in args.curricula]
    curricula = [json.loads(raw) for raw in inputs]
    matcher, inventory = load_matcher(include_short_contexts=True)
    if curricula[0]["excluded"] != inventory:
        raise ValueError("assistant replay used a different overlap filter")
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    assistant_count = 8000
    data = combine_curricula(curricula, helpful_examples(tokenizer, matcher, rng), rng, assistant_count)
    data["sources"] = dict(curricula=[hashlib.sha256(raw).hexdigest() for raw in inputs],
                           helpful_base=HELPFUL, assistant_ce_examples=assistant_count)
    encoded = json.dumps(data, separators=(",", ":")).encode()
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(data['train'])} examples sha256={hashlib.sha256(encoded).hexdigest()}", flush=True)


def train(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("requires a fresh output directory and a CUDA GPU")
    raw = args.choices.read_bytes()
    data = json.loads(raw)
    torch.manual_seed(17)
    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True)
    parameters = sum(param.numel() for param in model.parameters())
    if model.config.model_type != "llama" or parameters >= 150_000_000:
        raise ValueError("expected a Parth Llama export below 150M parameters")
    model.to("cuda")
    before = validate(model, data["dev"], BATCH_SIZE)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    fit(model, data["train"], "rank", LR, BATCH_SIZE)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    after = validate(model, data["dev"], BATCH_SIZE)
    count = len(data["train"])
    real, padded = batch_tokens(data["train"])
    report = dict(parent=str(args.parent), choices_sha256=hashlib.sha256(raw).hexdigest(),
                  training_examples=count, steps=(count + BATCH_SIZE - 1) // BATCH_SIZE,
                  seconds=seconds, examples_per_second=count / seconds,
                  option_tokens=real, padded_option_tokens=padded, option_tokens_per_second=real / seconds,
                  peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                  parameters=parameters, transfer=compare(before, after))
    args.output.mkdir()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    for name in ("tokenizer", "math_choices", "output"):
        build.add_argument(name, type=Path)
    followup = commands.add_parser("prepare-followup")
    reading = commands.add_parser("prepare-reading")
    procedure = commands.add_parser("prepare-procedure")
    for build_replay in (followup, reading, procedure):
        for name in ("tokenizer", "replay", "output"):
            build_replay.add_argument(name, type=Path)
    combined = commands.add_parser("prepare-combined")
    combined.add_argument("tokenizer", type=Path)
    combined.add_argument("output", type=Path)
    combined.add_argument("curricula", type=Path, nargs="+")
    run = commands.add_parser("train")
    for name in ("parent", "choices", "output"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "prepare-followup": prepare_followup, "prepare-reading": prepare_reading,
     "prepare-procedure": prepare_procedure, "prepare-combined": prepare_combined,
     "train": train}[args.command](args)


if __name__ == "__main__":
    main()
