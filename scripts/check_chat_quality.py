"""Compare raw deterministic replies using Parth's native chat formatting."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from parth.train.chat import chat_tokens, special_ids

SYSTEM = ("system", "You are Parth, a helpful chat assistant.")
# Two unrelated examples for a separate, disclosed inference-only comparison.
DEMO = [
    ("user", "Suggest something relaxing to do after work."),
    ("assistant", "Take a short walk or listen to your favorite music."),
    ("user", "What is a peninsula?"),
    ("assistant", "A peninsula is a piece of land surrounded by water on three sides."),
]
CASES = {
    "rewrite": [
        (
            "user",
            "Make this request polite but keep the deadline: Send me the map by noon.",
        )
    ],
    "explain": [
        ("user", "Why does a wet towel dry faster in a breeze? Use simple words.")
    ],
    "extract": [
        (
            "user",
            "My dentist is Dr. Patel. I see her on Friday at 3 pm. What time is my appointment?",
        )
    ],
    "grounding": [("user", "My sister bought a bike. What color is it?")],
    "format": [
        ("user", "Give me two vegetables, separated by a comma. No other words.")
    ],
    "dialogue": [
        ("user", "My puppy is named Miso."),
        ("assistant", "Nice! How old is Miso?"),
        ("user", "Six months. What is my puppy's name?"),
    ],
    "planning": [
        ("user", "How can I keep a sandwich cold on the bus if I have no fridge?")
    ],
    "arithmetic": [
        (
            "user",
            "I had 12 crayons, lent 3 to Sam, then got 2 back. How many do I have now?",
        )
    ],
    "writing": [("user", "Write a one-sentence bedtime story about a kitten.")],
    "factual": [("user", "What is the capital of France?")],
}


def decode_reply(tok, tokens, eos):
    stopped = eos in tokens
    body = tokens[: tokens.index(eos)] if stopped else tokens
    return {"answer": tok.decode(body).strip(), "stopped": stopped}


@torch.inference_mode()
def evaluate(
    path, limit=72, *, system=True, no_repeat=0, demo=False, cases=CASES, preview=None
):
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    special = special_ids(tok)
    pad, eos = special["<|pad|>"], special["<|eos|>"]
    rows = [
        chat_tokens(
            tok,
            ([SYSTEM] if system else []) + (DEMO if demo else []) + turns,
            generate=True,
        )[0]
        for turns in cases.values()
    ]
    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows])
    out = model.generate(
        input_ids=ids,
        attention_mask=ids.ne(pad).long(),
        pad_token_id=pad,
        eos_token_id=eos,
        do_sample=False,
        max_new_tokens=limit,
        no_repeat_ngram_size=no_repeat,
        suppress_tokens=[i for i in special.values() if i != eos],
    )
    result = {}
    for key, tokens in zip(cases, out[:, width:].tolist(), strict=True):
        result[key] = decode_reply(tok, tokens, eos)
        if preview is not None:
            result[key]["preview"] = decode_reply(tok, tokens[:preview], eos)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--no-system", action="store_true")
    parser.add_argument("--no-repeat", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    for folder in args.checkpoints:
        print(
            json.dumps(
                {
                    str(folder): evaluate(
                        folder,
                        system=not args.no_system,
                        no_repeat=args.no_repeat,
                        demo=args.demo,
                    )
                }
            ),
            flush=True,
        )
