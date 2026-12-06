import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from parth.data.decontam import NGRAM, contains_overlap, load_matcher, words
from parth.data.shards import DTYPE, ShardWriter, sha256_file
from parth.train.chat import SFT, TARGET, chat_tokens, special_ids


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str
    files: tuple


SOURCES = (
    Source("HuggingFaceTB/smol-smoltalk", "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc", "Apache-2.0",
           tuple(f"data/train-{i:05d}-of-00004.parquet" for i in range(4))),
    Source("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT",
           ("main/train-00000-of-00001.parquet",)),
)
ADDITIONAL_MATH = (
    Source("microsoft/orca-math-word-problems-200k", "29255d1770cc4eac66e5e7fa378cba542c026350", "MIT",
           ("data/train-00000-of-00001.parquet",)),
    Source("openbmb/UltraData-Math", "fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87", "Apache-2.0",
           ("data/UltraData-Math-L3/QA-Synthetic/UltraData-Math-L3-QA-Synthetic-part-0000-of-50.parquet",)),
)
SOLUTION_START = re.compile(r"\n(?=To (?:solve|find|determine|calculate|answer|compute)\b)")
REPLAY = Source("openbmb/Ultra-FineWeb", "02c85641e3d19a854be2e09139c25adaa9518063", "Apache-2.0",
                ("data/ultrafineweb_en/ultrafineweb-en-part-0001-of-2048.parquet",))


def examples(source):
    for file in source.files:
        path = hf_hub_download(source.repo, file, revision=source.revision, repo_type="dataset", token=False)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if source.repo == "openai/gsm8k":
                    rationale = re.sub(r"<<[^<>]*>>", "", row["answer"]).replace("#### ", "Answer: ")
                    yield [("user", row["question"]), ("assistant", rationale)]
                elif source.repo == "microsoft/orca-math-word-problems-200k":
                    yield [("user", row["question"]), ("assistant", row["answer"])]
                elif source.repo == "openbmb/UltraData-Math":
                    turns = SOLUTION_START.split(row["content"], maxsplit=1)
                    if len(turns) == 2 and turns[0].rstrip().endswith(("?", ".")):
                        yield [("user", turns[0]), ("assistant", turns[1])]
                elif source == REPLAY:
                    yield row["content"]
                else:
                    yield [(turn["role"], turn["content"]) for turn in row["messages"]]


def training_row(tokenizer, messages, length, matcher):
    if any(contains_overlap(matcher, text) for text in [
        *(content for _, content in messages), " ".join(content for _, content in messages)
    ]):
        return None, "overlap"
    try:
        ids, mask = chat_tokens(tokenizer, messages)
    except ValueError:
        return None, "invalid"
    if len(ids) > length + 1:
        return None, "long"
    row = np.full(length + 1, tokenizer.token_to_id("<|pad|>"), dtype=DTYPE)
    row[:len(ids)] = np.asarray(ids, dtype=DTYPE) | (np.asarray(mask, dtype=DTYPE) * TARGET)
    return row, "kept"


def concise_chat(messages):
    replies = [words(text) for role, text in messages if role == "assistant"]
    if not replies or any(not reply for reply in replies):
        return False
    if len(replies) == 1 and len(replies[0]) > 95:
        return False
    return all(len(reply) <= 150 and len(set(zip(*(reply[i:] for i in range(5))))) == max(0, len(reply) - 4)
               for reply in replies)


def replay_row(tokenizer, text, length, matcher, special):
    if not text or len(text) > 100_000 or any(token in text for token in special):
        return None, "invalid"
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    end = min(length, 128)
    ids = tokens[:end]
    if len(ids) < min(48, end):
        return None, "invalid"
    if contains_overlap(matcher, tokenizer.decode(ids, skip_special_tokens=False)):
        return None, "overlap"
    if len(tokens) < end:
        ids.append(special["<|eos|>"])
    row = np.full(length + 1, special["<|pad|>"], dtype=DTYPE)
    row[0] = special["<|bos|>"]
    row[1:len(ids) + 1] = np.asarray(ids, dtype=DTYPE) | TARGET
    return row, "kept"


def build(output, tokenizer_path, length, per_source, *, math_cot=False, chat_limit=None,
          replay_limit=0, concise=False):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = tokenizer.get_vocab_size()
    if vocab > TARGET:
        raise ValueError("SFT uses one bit of each uint16 for the assistant target mask")
    special = special_ids(tokenizer)
    matcher, benchmark = load_matcher(include_short_contexts=True)
    output.mkdir()
    (output / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
    sources = SOURCES + ADDITIONAL_MATH if math_cot else SOURCES
    limits = [chat_limit or per_source] + [per_source] * (len(sources) - 1)
    if replay_limit:
        sources += (REPLAY,)
        limits.append(replay_limit)
    counters = [{"kept": 0, "overlap": 0, "invalid": 0, "long": 0} for _ in sources]
    active = list(enumerate(map(examples, sources)))
    with ShardWriter(output, sequence_length=length + 1, shard_sequences=1024) as writer:
        while active:
            index, stream = min(active, key=lambda item: counters[item[0]]["kept"] / limits[item[0]])
            row = None
            for messages in stream:
                if sources[index] == REPLAY:
                    row, result = replay_row(tokenizer, messages, length, matcher, special)
                elif index == 0 and concise and not concise_chat(messages):
                    row, result = None, "invalid"
                else:
                    row, result = training_row(tokenizer, messages, length, matcher)
                counters[index][result] += 1
                if row is not None:
                    writer.append(row)
                    break
            if row is None or counters[index]["kept"] == limits[index]:
                active.remove((index, stream))
    if any(count["kept"] == 0 for count in counters):
        raise ValueError("at least one SFT source had no usable examples")
    if replay_limit and [count["kept"] for count in counters] != limits:
        raise ValueError("at least one source could not meet the requested replay mixture")
    manifest = {
        "format": "parth-uint16-v1", "dtype": "<u2", "objective": SFT,
        "sequence_length": length + 1, "total_tokens": sum(entry["tokens"] for entry in writer.shards),
        "shards": writer.shards, "tokenizer": {"file": "tokenizer.json", "sha256": sha256_file(tokenizer_path),
                                              "vocab_size": vocab, "special_tokens": special},
        "sources": [dict(asdict(source), **count) for source, count in zip(sources, counters)],
        "concise_chat": concise,
        "decontamination": {"ngram": NGRAM, "short_contexts": True,
                            "benchmarks": benchmark, "indexed_ngrams": len(matcher)},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({source.repo: count for source, count in zip(sources, counters)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build pinned, decontaminated Parth SFT records.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--per-source", type=int, default=7500)
    parser.add_argument("--math-cot", action="store_true", help="Include Orca Math and OpenBMB UltraData-Math")
    parser.add_argument("--chat-limit", type=int, help="Override the smol-smoltalk cap")
    parser.add_argument("--replay-limit", type=int, default=0, help="Include this many Ultra-FineWeb next-token rows")
    parser.add_argument("--concise-chat", action="store_true", help="Exclude long single replies and repeated phrases")
    args = parser.parse_args()
    if (min(args.length, args.per_source) < 1 or args.replay_limit < 0
            or (args.chat_limit is not None and args.chat_limit < 1)):
        parser.error("length and per-source limit must be positive")
    build(args.output, args.tokenizer, args.length, args.per_source, math_cot=args.math_cot,
          chat_limit=args.chat_limit, replay_limit=args.replay_limit, concise=args.concise_chat)


if __name__ == "__main__":
    main()
