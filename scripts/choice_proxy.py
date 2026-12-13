"""Offline CPU diagnostic for the choice pilot. No benchmark data or pretrained weights."""

import argparse
import copy
import random

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from parth.data.tokenizer import train_bpe
from scripts.train_choice_pilot import encode, examples, fit, score_batch, validate


def rotate_questions(items):
    rotated = []
    for (rows, start, chars, gold), (other, boundary, _, _) in zip(items, items[1:] + items[:1]):
        options = [other[0][:boundary] + row[start:] for row in rows]
        rotated.append((options, boundary, chars, gold))
    return rotated


@torch.no_grad()
def check_scores(model, items):
    # Compare the padded, selective projection against full causal LM logits.
    rows, start, chars, _ = items[1]
    batch = [items[0], (rows[:2], start, chars[:2], 1)]
    scores, _, _ = score_batch(model, batch)
    for i, (options, start, chars, _) in enumerate(batch):
        for j, row in enumerate(options):
            ids = torch.tensor([row])
            logp = model(ids).logits[0, start - 1 : -1].log_softmax(-1)
            expected = logp.gather(1, ids[0, start:, None]).sum() / chars[j]
            torch.testing.assert_close(scores[i, j], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-curve", action="store_true")
    args = parser.parse_args()
    pool = list(examples("math", 17))
    random.Random(42).shuffle(pool)
    train, held = [], []
    for row in pool:
        first_operand = int(row[0].split()[3])
        (held if first_operand >= 90 else train).append(row)
    train = train[:4096]
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=train_bpe([row[0] for row in train], 300))
    train = [encode(tokenizer, *row, 256) for row in train]
    dev = {"math": [encode(tokenizer, *row, 256) for row in held[:1024]]}
    if args.learning_curve:
        dev["swapped"] = rotate_questions(dev["math"])
    for seed in [17] if args.learning_curve else [17, 18, 19]:
        torch.manual_seed(seed)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                tie_word_embeddings=True,
            )
        )
        print("seed", seed, "parameters", model.num_parameters())
        check_scores(model, train)
        validate(model, dev, 32)
        if args.learning_curve:
            for epoch in range(5):
                random.Random(epoch).shuffle(train)
                # Restart Adam each pass for this diagnostic.
                fit(model, train, "rank", 0.002, 64)
                print("pass", epoch + 1)
                validate(model, dev, 32)
        else:
            for objective in ["ce", "rank"]:
                candidate = copy.deepcopy(model)
                fit(candidate, train, objective, 0.001, 32)
                print(objective)
                validate(candidate, dev, 32)


if __name__ == "__main__":
    main()
