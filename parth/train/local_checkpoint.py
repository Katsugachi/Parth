import json
import shutil

from parth.data.manifest import run_prefix
from parth.data.shards import sha256_file

DIRECTORY = "parth-checkpoint"
POINTER = "latest.json"


def valid_cursor(meta):
    step, row, batch = meta["step"], meta["row"], meta["batch_rows"]
    offset = meta.get("row_offset", 0)
    adam_offset = meta.get("optimizer_step_offset", 0)
    return (all(type(value) is int for value in (step, row, batch, offset, adam_offset))
            and step >= 0 and row > 0 and 0 <= offset < batch
            and row == step * batch + offset and adam_offset >= 0 and step + adam_offset > 0)


def read_checkpoint(directory):
    meta = json.loads((directory / POINTER).read_text())
    suffix = {"cuda": "pt", "tpu": "npz"}[meta["backend"]]
    expected = f"step-{meta['step']:09d}.{suffix}"
    if meta["version"] != 1 or meta["state"] != expected:
        raise ValueError(f"invalid local checkpoint: {directory}")
    return meta, directory / expected


class LocalCheckpoints:
    def __init__(self, output, input_root=None, expected_step=None, input_name=DIRECTORY):
        self.output = output
        self.input_root = input_root
        self.expected_step = expected_step
        self.input_name = input_name
        self.state = None

    def latest(self, run):
        run_prefix(run)
        if (self.output / POINTER).exists():
            meta, state = read_checkpoint(self.output)
            if meta["checkpoint_run"] != run:
                raise ValueError("output checkpoint does not match the expected run")
            if self.expected_step is None or meta["step"] >= self.expected_step:
                self.state = state
                return meta
        return self.latest_mounted(run)

    def latest_mounted(self, run):
        run_prefix(run)
        if self.input_root is None:
            return None
        matches = [path.parent for path in self.input_root.rglob(f"{self.input_name}/{POINTER}")]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one Kaggle input checkpoint, found {len(matches)}")
        meta, state = read_checkpoint(matches[0])
        if meta["checkpoint_run"] != run or (self.expected_step is not None and meta["step"] != self.expected_step):
            raise ValueError("mounted checkpoint does not match the expected run or step")
        self.state = state
        return meta

    def download(self, meta, directory):
        if sha256_file(self.state) != meta["sha256"]:
            raise ValueError("checkpoint checksum does not match metadata")
        return self.state

    def save(self, run, meta, file):
        self.output.mkdir(parents=True, exist_ok=True)
        state = self.output / f"step-{meta['step']:09d}{file.suffix}"
        temporary = self.output / "state.tmp"
        shutil.copyfile(file, temporary)
        temporary.replace(state)
        record = dict(meta, version=1, state=state.name, sha256=sha256_file(state), checkpoint_run=run)
        pointer = self.output / "latest.tmp"
        pointer.write_text(json.dumps(record, sort_keys=True, allow_nan=False))
        pointer.replace(self.output / POINTER)
        for old in self.output.glob(f"step-*{file.suffix}"):
            if old != state:
                old.unlink()
        print(f"CHECKPOINT step={meta['step']} row={meta['row']} loss={meta['loss']:.6f} file={state.name}", flush=True)
