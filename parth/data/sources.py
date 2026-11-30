import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_url

from .decontam import contains_overlap

ROLES = ("system", "user", "assistant")
MAX_DOCUMENT_CHARS = 2**20
EOS = "<|eos|>"
SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", EOS, *(f"<|{role}|>" for role in ROLES)]


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    directory: str
    column: str
    weight: int
    license: str
    prefix: str = ""


SOURCES = (
    Source("ultrafineweb-en", "openbmb/Ultra-FineWeb", "02c85641e3d19a854be2e09139c25adaa9518063",
           "data/ultrafineweb_en", "content", 54, "apache-2.0"),
    Source("fineweb-edu", "HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
           "sample/100BT", "text", 24, "odc-by"),
    Source("ultradata-math", "openbmb/UltraData-Math", "fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87",
           "data/UltraData-Math-L3/QA-Synthetic", "content", 8, "apache-2.0"),
    Source("cosmopedia-v2", "HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f",
           "cosmopedia-v2", "text", 8, "odc-by", "train-"),
    Source("finemath-4plus", "HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594",
           "finemath-4plus", "text", 4, "odc-by", "train-"),
    Source("ultradata-code-python", "openbmb/UltraData-Code", "8ce985cfd4522832c8b986e05968c87fffa0c66a",
           "data/UltraData-Code-L2/py", "content", 1, "apache-2.0"),
    Source("ultrachat-sft", "HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
           "data", "messages", 1, "mit", "train_sft-"),
)


def plan_files(seed, parts=1, part=0, excluded=None):
    excluded = excluded or {}
    def locate(spec):
        tree = HfApi().list_repo_tree(
            spec.repo, spec.directory, repo_type="dataset", revision=spec.revision, token=False,
        )
        files = sorted(item.path for item in tree if item.path.endswith(".parquet")
                       and item.path.rsplit("/", 1)[-1].startswith(spec.prefix))
        if not files:
            raise ValueError(f"no matching parquet files: {spec.name}")
        random.Random(f"{seed}:{spec.name}").shuffle(files)
        return [path for path in files if path not in excluded.get(spec.name, ())][part::parts]

    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        return dict(zip(SOURCES, pool.map(locate, SOURCES)))


def render_document(value, column):
    if column != "messages":
        return value
    if not value:
        return ""
    return "\n".join(f"<|{message['role']}|>\n{message['content']}" for message in value
                     if message["role"] in ROLES)


class Documents:
    def __init__(self, spec, paths, matcher):
        self.spec, self.paths, self.matcher = spec, paths, matcher
        self.counts = Counter(seen=0, kept=0, blocked=0, skipped=0)
        self.opened = []

    def __iter__(self):
        for path in self.paths:
            self.opened.append(path)
            url = hf_hub_url(self.spec.repo, path, repo_type="dataset", revision=self.spec.revision)
            with fsspec.open(url, block_size=4 * 2**20) as remote:
                rows = pq.ParquetFile(remote).iter_batches(batch_size=256, columns=[self.spec.column])
                for batch in rows:
                    for value in batch.column(0).to_pylist():
                        text = render_document(value, self.spec.column)
                        self.counts["seen"] += 1
                        if not text or len(text) > MAX_DOCUMENT_CHARS or not text.strip():
                            self.counts["skipped"] += 1
                        elif contains_overlap(self.matcher, text):
                            self.counts["blocked"] += 1
                        else:
                            self.counts["kept"] += 1
                            yield text
