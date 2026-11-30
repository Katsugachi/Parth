from contextlib import closing

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .sources import SPECIAL_TOKENS, Documents

VOCAB_SIZE = 32768


def train_bpe(documents, vocab_size=VOCAB_SIZE):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(documents, trainer=trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    ))
    return tokenizer


def sample_mix(plan, matcher, sample_bytes):
    weights = sum(spec.weight for spec, paths in plan.items() if paths)
    for spec, paths in plan.items():
        if not paths:
            continue
        target = max(1, round(sample_bytes * spec.weight / weights))
        seen = 0
        with closing(iter(Documents(spec, paths, matcher))) as docs:
            for text in docs:
                yield text
                seen += len(text.encode("utf-8"))
                if seen >= target:
                    break
        if seen < target:
            raise ValueError(f"{spec.name} supplied only {seen} of {target} tokenizer sample bytes")
