import json
import re
import tempfile
from pathlib import Path
from time import perf_counter

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError
from tokenizers import Tokenizer

from .shards import read_shard, sha256_file


def run_prefix(run):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run):
        raise ValueError("run name must be 1–64 letters, digits, periods, hyphens or underscores")
    return f"runs/{run}"


def parse_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["format"] != "parth-uint16-v1" or manifest["dtype"] != "<u2":
        raise ValueError("not a Parth uint16 shard manifest")
    if manifest["sequence_length"] < 1 or not manifest["shards"]:
        raise ValueError("empty run or invalid sequence length")
    if sum(entry["tokens"] for entry in manifest["shards"]) != manifest["total_tokens"]:
        raise ValueError("manifest shard sizes do not add up to total")
    if manifest["tokenizer"]["file"] != "tokenizer.json" or any(
        entry["file"] != f"shard-{i:05d}.bin" for i, entry in enumerate(manifest["shards"])
    ):
        raise ValueError("invalid manifest filenames")
    return manifest


def validate_tokenizer(path, metadata):
    tokenizer = Tokenizer.from_file(str(path))
    if sha256_file(path) != metadata["sha256"] or tokenizer.get_vocab_size() != metadata["vocab_size"]:
        raise ValueError("tokenizer checksum or vocabulary does not match manifest")
    if any(tokenizer.token_to_id(token) != index for token, index in metadata["special_tokens"].items()):
        raise ValueError("tokenizer special tokens do not match manifest")
    return tokenizer


def publish(output, repo, run):
    prefix = run_prefix(run)
    manifest = parse_manifest(output / "manifest.json")
    validate_tokenizer(output / manifest["tokenizer"]["file"], manifest["tokenizer"])
    files = ["manifest.json", manifest["tokenizer"]["file"]]
    for entry in manifest["shards"]:
        read_shard(output / entry["file"], entry, manifest["sequence_length"], manifest["tokenizer"]["vocab_size"])
        files.append(entry["file"])

    api = HfApi(token=True)
    try:
        info = api.dataset_info(repo)
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        info = api.dataset_info(repo)
    if not info.private:
        raise ValueError(f"refusing to upload pretraining tokens to non-private dataset {repo}")
    if api.get_paths_info(repo, prefix, repo_type="dataset", revision=info.sha):
        raise ValueError(f"{prefix} already exists; use a new run name")
    start = perf_counter()
    commit = api.upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=output, path_in_repo=prefix,
        parent_commit=info.sha, allow_patterns=files, commit_message=f"Upload Parth token run {run}",
    )
    print(f"Uploaded {manifest['total_tokens']:,} tokens to {repo}/{prefix} in "
          f"{perf_counter() - start:.1f} seconds; revision {commit.oid}", flush=True)
    return commit.oid


class RemoteRun:
    def __init__(self, repo, run, revision=None, token=True):
        self.repo, self.prefix, self.token = repo, run_prefix(run), token
        info = HfApi(token=token).dataset_info(repo, revision=revision)
        if not info.private:
            raise ValueError(f"expected a private Hugging Face dataset: {repo}")
        self.revision = info.sha
        self.manifest = parse_manifest(self.download("manifest.json"))

    def download(self, filename, directory=None):
        return Path(hf_hub_download(
            self.repo, f"{self.prefix}/{filename}", repo_type="dataset", revision=self.revision,
            token=self.token, local_dir=directory,
        ))

    def load_tokenizer(self):
        meta = self.manifest["tokenizer"]
        return validate_tokenizer(self.download(meta["file"]), meta)

    def load_shard(self, index, directory):
        entry = self.manifest["shards"][index]
        file = self.download(entry["file"], directory=directory)
        try:
            return read_shard(file, entry, self.manifest["sequence_length"],
                              self.manifest["tokenizer"]["vocab_size"])
        finally:
            file.unlink()

    def iter_shards(self, start=0, stride=1, scratch=None):
        if not 0 <= start < stride:
            raise ValueError("start must be a non-negative index less than stride")
        with tempfile.TemporaryDirectory(prefix="parth-token-stream-", dir=scratch) as path:
            for index in range(start, len(self.manifest["shards"]), stride):
                yield self.load_shard(index, path)


def verify(repo, run, revision):
    start = perf_counter()
    remote = RemoteRun(repo, run, revision)
    tokenizer = remote.load_tokenizer()
    digits = tokenizer.encode("1234567890").tokens
    if digits != list("1234567890"):
        raise ValueError(f"expected individual digit tokens, got {digits}")
    total = sum(ids.size for ids in remote.iter_shards())
    if total != remote.manifest["total_tokens"]:
        raise ValueError("streamed token count does not match manifest")
    print(f"Verified {total:,} tokens across {len(remote.manifest['shards'])} private shards "
          f"at {remote.revision} in {perf_counter() - start:.1f} seconds", flush=True)
    return total
