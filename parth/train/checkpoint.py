import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

from parth.data.manifest import run_prefix
from parth.data.shards import sha256_file


class Checkpoints:
    def __init__(self, repo, *, branch=None):
        self.repo, self.api, self.branch = repo, HfApi(token=True), branch
        ref = {"revision": branch} if branch else {}
        try:
            info = self.api.model_info(repo, **ref)
        except RepositoryNotFoundError:
            if branch:
                raise
            self.api.create_repo(repo, private=True, exist_ok=True)
            info = self.api.model_info(repo)
        if not info.private:
            raise ValueError(f"refusing to use public checkpoint repo {repo}")
        self.revision = info.sha

    def latest(self, run):
        path = f"{run_prefix(run)}/latest.json"
        try:
            file = hf_hub_download(self.repo, path, revision=self.revision, token=True)
        except EntryNotFoundError:
            return None
        meta = json.loads(Path(file).read_text())
        expected = self.state_path(run, meta)
        if meta["version"] != 1 or meta["state"] != expected:
            raise ValueError(f"invalid checkpoint metadata: {path}")
        return meta

    @staticmethod
    def state_path(run, meta):
        suffix = {"cuda": "pt", "tpu": "npz"}[meta["backend"]]
        return f"{run_prefix(run)}/step-{meta['step']:09d}.{suffix}"

    def download(self, meta, directory):
        file = Path(hf_hub_download(self.repo, meta["state"], revision=self.revision,
                                    token=True, local_dir=directory))
        if sha256_file(file) != meta["sha256"]:
            raise ValueError("checkpoint checksum does not match metadata")
        return file

    def save(self, run, meta, file):
        meta = dict(meta, version=1, sha256=sha256_file(file), state=self.state_path(run, meta))
        latest = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
        result = self.api.create_commit(
            self.repo, parent_commit=self.revision, commit_message=f"{run}: checkpoint {meta['step']}",
            revision=self.branch,
            operations=[
                CommitOperationAdd(path_in_repo=meta["state"], path_or_fileobj=file),
                CommitOperationAdd(path_in_repo=f"{run_prefix(run)}/latest.json", path_or_fileobj=latest),
            ],
        )
        self.revision = result.oid
        print(f"CHECKPOINT step={meta['step']} row={meta['row']} loss={meta['loss']:.6f} revision={result.oid}",
              flush=True)
