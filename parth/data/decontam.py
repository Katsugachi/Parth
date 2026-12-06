import json
import re
import unicodedata
from dataclasses import dataclass
from itertools import chain

import ahocorasick
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

NGRAM = 13
WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class Benchmark:
    kind: str
    repo: str
    revision: str
    files: tuple[str, ...]


BENCHMARKS = (
    Benchmark("arc", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", tuple(
        f"ARC-{level}/{split}-00000-of-00001.parquet"
        for level in ("Easy", "Challenge") for split in ("test", "validation")
    )),
    Benchmark("hellaswag", "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", (
        "data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet",
    )),
    Benchmark("piqa", "baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", (
        "piqa_test.parquet", "piqa_validation.parquet",
    )),
    Benchmark("arithmark", "AxiomicLabs/ArithMark-3.0", "6f6e59dd9b7e2c63455f7af7f838f9ecc3d0a746", (
        "arithmark-3.jsonl",
    )),
    Benchmark("arithmark", "AxiomicLabs/ArithMark-2.0", "5bd986c7305dcccec88432d630aae1ac9280a71f", (
        "arithmark_2.0.jsonl",
    )),
)


def words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def benchmark_texts(kind, row):
    if kind == "arc":
        context, options = row["question"], row["choices"]["text"]
    elif kind == "piqa":
        context, options = row["goal"], (row["sol1"], row["sol2"])
    elif kind == "arithmark":
        context, options = row["ctx"], row["endings"]
    elif kind == "hellaswag":
        context, options = row["ctx"], row["endings"]

        def clean(text):
            return re.sub(r"\[.*?\]", "", text.replace(" [title]", ". "))

        raw = chain((context,), options, (f"{context} {option}" for option in options))
        harness = clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b']}")
        return chain(raw, (harness,), (clean(option) for option in options),
                     (f"{harness} {clean(option)}" for option in options))
    else:
        raise ValueError(f"unknown benchmark kind: {kind}")
    return chain((context,), options, (f"{context} {option}" for option in options))


def build_matcher(texts, short_contexts=()):
    matcher = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for text in texts:
        tokens = words(text)
        for start in range(len(tokens) - NGRAM + 1):
            matcher.add_word(" " + " ".join(tokens[start:start + NGRAM]) + " ", 1)
    for text in short_contexts:
        tokens = words(text)
        if 0 < len(tokens) < NGRAM:
            context = " " + " ".join(tokens) + " "
            matcher.add_word(f"\0{context}\0" if len(tokens) == 1 else context, 1)
    if len(matcher):
        matcher.make_automaton()
    return matcher


def contains_overlap(matcher, text):
    return bool(len(matcher)) and next(matcher.iter("\0 " + " ".join(words(text)) + " \0"), None) is not None


def load_matcher(*, include_short_contexts=False):
    inventory = []
    short_contexts = set()

    def inputs():
        for spec in BENCHMARKS:
            for file in spec.files:
                path = hf_hub_download(spec.repo, file, revision=spec.revision, repo_type="dataset", token=False)
                if file.endswith(".parquet"):
                    rows = (row for batch in pq.ParquetFile(path).iter_batches() for row in batch.to_pylist())
                else:
                    with open(path, encoding="utf-8") as stream:
                        rows = [json.loads(line) for line in stream if line.strip()]
                count = 0
                for row in rows:
                    count += 1
                    texts = iter(benchmark_texts(spec.kind, row))
                    context = next(texts)
                    if include_short_contexts and len(words(context)) < NGRAM:
                        short_contexts.add(context)
                    yield context
                    yield from texts
                if not count:
                    raise ValueError(f"empty benchmark split {spec.repo}/{file}")
                inventory.append({"repo": spec.repo, "revision": spec.revision, "file": file, "rows": count})

    matcher = build_matcher(inputs(), short_contexts)
    if not len(matcher):
        raise ValueError("empty benchmark index")
    return matcher, inventory
