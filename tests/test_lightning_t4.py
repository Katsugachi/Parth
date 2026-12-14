import json

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from parth.train.chat import TARGET
from scripts import lightning_data as data
from scripts import lightning_t4 as run


def test_rewrite_preserves_instruction():
    item = {
        "source": data.REWRITE,
        "messages": [
            {"role": r, "content": t}
            for r, t in [
                ("system", "Make this shorter."),
                ("user", "I will be there."),
                ("assistant", "I'll come."),
            ]
        ],
    }
    assert data.messages(item, 3)[1:] == [
        ("user", "Make this shorter.\n\nI will be there."),
        ("assistant", "I'll come."),
    ]
    assert data.BLOCK.search("Which of the following is true?")
    assert data.BLOCK.search("a question\nA. red\nB. blue")


def test_index_unique_and_locked():
    index = json.loads(data.INDEX.read_text())
    assert (
        len(dict(index["rows"])) == len(index["rows"]) == sum(index["counts"].values())
    )
    assert {end for _, end in index["rows"]} <= {2, 3, 4, 6}


def test_tiny_training_selects_and_reloads_best(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "BASE", tmp_path)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        (tmp_path / f).write_text("{}")
    losses = iter([3.0, 2.0, 2.1])
    monkeypatch.setattr(run, "validation", lambda *_: next(losses))
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            pad_token_id=0,
        )
    )
    rows = np.tile(
        np.array([1, 3, 4, 5, 6 | TARGET, 2 | TARGET, 0], dtype=np.uint16), (24, 1)
    )
    out = tmp_path / "trial"
    result = run.fit(model, rows, rows, out, validation_interval=1)
    assert result["selected_step"] == 1
    assert len(result["validation"]) == 2
    saved = LlamaForCausalLM.from_pretrained(out / "best", local_files_only=True)
    assert any(
        not torch.equal(x, y)
        for x, y in zip(saved.parameters(), model.parameters(), strict=True)
    )
    with pytest.raises(FileExistsError):
        run.fit(model, rows, rows, out)


def test_mix_preserves_human_targets_and_zero_pads():
    extra = np.array([[1, 3, 4, 5 | TARGET, 2 | TARGET]], dtype=np.uint16)
    human = np.array([[1, 3, 2 | TARGET]], dtype=np.uint16)
    combined = run.combine(extra, human)
    assert combined.dtype == np.uint16
    assert combined.tolist() == [extra[0].tolist(), [1, 3, 2 | TARGET, 0, 0]]


def test_replay_detects_changed_content(tmp_path, monkeypatch):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"rows": [[0, 2]], "sha256": "wrong"}))
    monkeypatch.setattr(data, "INDEX", path)
    monkeypatch.setattr(
        data, "source", lambda: [{"source": data.MAGPIE, "messages": []}]
    )
    monkeypatch.setattr(data, "pack", lambda *_: np.array([0]))
    with pytest.raises(ValueError, match="digest mismatch"):
        data.replay(None)
