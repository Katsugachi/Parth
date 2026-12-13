import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from parth.data.hub import validate_tokenizer
from parth.data.shards import sha256_file
from parth.train.chat import chat_tokens, special_ids
from parth.train.checkpoint import Checkpoints
from parth.train.local_checkpoint import read_checkpoint
from parth.train.throughput import Decoder

PROMPTS = (
    "Say hello, introduce yourself, and ask me one friendly question.",
    "Explain rain to an eight-year-old in two sentences.",
    "Write a polite message asking to move an appointment from Tuesday to Friday.",
    "I have 14 apples and give away 6. How many are left? Explain briefly.",
    "Tell me one thing you know about octopuses. Keep it short.",
    "I forgot what I was going to ask. What could I do to remember?",
)


def load_model(model, backend, path, pad):
    if backend == "cuda":
        import torch

        from parth.train.cuda import CausalLM

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        network = CausalLM(model).to(device).eval()
        state = torch.load(path, map_location="cpu", weights_only=True)
        network.load_state_dict(state["model"])

        def logits(ids):
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
                return network(torch.tensor([ids], device=device), last_only=True)[0, 0].float().cpu().numpy()

    else:
        import jax
        import jax.numpy as jnp

        from parth.train.tpu import decoder_functions, read_state

        init, _, forward = decoder_functions(model)
        params = jax.device_put(read_state(path, init, jax.random.key(0))[0])
        compiled = jax.jit(forward)

        def logits(ids):
            padded = jnp.asarray([ids + [pad] * (model.length - len(ids))], dtype=jnp.int32)
            return np.asarray(compiled(params, padded, jnp.int32(len(ids) - 1))[0])

    return logits


def load_hf_export(path):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True).to(device).eval()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if tokenizer.get_vocab_size() != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary does not match the checkpoint")

    @torch.inference_mode()
    def logits(ids):
        with torch.autocast(device.type, dtype=torch.float16):
            return model(torch.tensor([ids], device=device), use_cache=False,
                         logits_to_keep=1).logits[0, 0].float().cpu().numpy()

    return tokenizer, model.config.max_position_embeddings, logits


def reply(tokenizer, logits, messages, context, max_new, temperature, top_k, rng):
    special = special_ids(tokenizer)
    eos = special["<|eos|>"]
    history = list(messages)
    while True:
        ids, _ = chat_tokens(tokenizer, history, generate=True)
        if len(ids) < context:
            break
        start = int(history[0][0] == "system")
        if len(history) - start <= 1:
            raise ValueError("prompt does not fit the context window")
        del history[start:start + 2]
    generated = []
    for _ in range(min(max_new, context - len(ids))):
        scores = np.array(logits(ids), dtype=np.float64)
        scores[[value for value in special.values() if value != eos]] = -np.inf
        if temperature == 0:
            token = int(np.argmax(scores))
        else:
            k = min(top_k, len(scores))
            choices = np.argpartition(scores, -k)[-k:]
            selected = scores[choices]
            weights = np.exp((selected - selected.max()) / temperature)
            token = int(rng.choice(choices, p=weights / weights.sum()))
        if token == eos:
            break
        ids.append(token)
        generated.append(token)
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def consensus_reply(first, sample, count):
    replies = {}
    votes = Counter()
    for answer in [first, *(sample() for _ in range(count - 1))]:
        tokens = answer.casefold().split()
        phrases = list(zip(*(tokens[i:] for i in range(4))))
        if not tokens or len(set(phrases)) != len(phrases):
            continue
        key = " ".join(tokens)
        replies.setdefault(key, answer)
        votes[key] += 1
    if not votes:
        return first
    key, votes_for_key = votes.most_common(1)[0]
    if votes_for_key > count // 2:
        return replies[key]
    return replies.get(" ".join(first.casefold().split()), next(iter(replies.values())))


def kd_samples(checkpoint, max_new, temperature, top_k, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from parth.train.kd import register_memory_model

    register_memory_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    rng = torch.Generator(device).manual_seed(seed)

    @torch.inference_mode()
    def sample(prompt, temp):
        prefix = tokenizer(f"User: {prompt}\nAssistant:", return_tensors="pt").input_ids.to(device)
        ids = prefix
        for _ in range(min(max_new, model.config.max_position_embeddings - prefix.shape[1])):
            logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
            if temp:
                values, choices = logits.topk(min(top_k, logits.numel()))
                token = choices[torch.multinomial((values / temp).softmax(-1), 1, generator=rng)]
            else:
                token = logits.argmax().view(1)
            if token.item() == tokenizer.eos_token_id:
                break
            ids = torch.cat((ids, token.view(1, 1)), dim=1)
        return tokenizer.decode(ids[0, prefix.shape[1]:], skip_special_tokens=True).strip()

    for prompt in PROMPTS:
        print(json.dumps({"prompt": prompt, "greedy": sample(prompt, 0),
                          "sampled": sample(prompt, temperature)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run a manual Parth fluency check.")
    parser.add_argument("--tokenizer", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Local parth-checkpoint directory")
    source.add_argument("--hf-checkpoint", type=Path, help="Local Parth Transformers export")
    source.add_argument("--run", help="Checkpoint run in the private HF repo")
    source.add_argument("--kd-checkpoint", type=Path, help="Run fixed prompts on a KD proxy HF export")
    parser.add_argument("--checkpoint-repo", default="Katsugachi/parth-ckpt")
    parser.add_argument("--prompts", action="store_true", help="Run the fixed prompts in greedy and sampled modes")
    parser.add_argument("--system", default="You are Parth, a helpful chat assistant.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-new", type=int, default=96)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--chat-samples", type=int, default=1,
                        help="Try sampled continuations for chat-only majority voting (default: disabled)")
    args = parser.parse_args()
    if not np.isfinite(args.temperature) or args.temperature < 0 or min(args.top_k, args.max_new) < 1:
        parser.error("temperature must be finite and nonnegative; token limits must be positive")
    if args.chat_samples < 1 or (args.chat_samples > 1 and args.temperature == 0):
        parser.error("chat sample count must be positive; voting requires sampling")
    if args.kd_checkpoint:
        if not args.prompts or args.chat_samples != 1:
            parser.error("--kd-checkpoint requires --prompts and does not support voting")
        kd_samples(args.kd_checkpoint, args.max_new, args.temperature, args.top_k, args.seed)
        return
    if args.hf_checkpoint:
        tokenizer, context, logits = load_hf_export(args.hf_checkpoint)
    else:
        if args.tokenizer is None:
            parser.error("--tokenizer is required for native checkpoints")
        if args.checkpoint:
            meta, path = read_checkpoint(args.checkpoint)
            if sha256_file(path) != meta["sha256"]:
                raise ValueError("local checkpoint checksum mismatch")
        else:
            store = Checkpoints(args.checkpoint_repo)
            meta = store.latest(args.run)
            if not meta:
                raise ValueError(f"checkpoint run not found: {args.run}")
            path = store.download(meta, None)

        from tokenizers import Tokenizer

        model = Decoder(**meta["model"])
        special = special_ids(Tokenizer.from_file(str(args.tokenizer)))
        tokenizer = validate_tokenizer(args.tokenizer, {"sha256": meta["data"]["tokenizer"],
                                                         "vocab_size": model.vocab, "special_tokens": special})
        context = model.length
        logits = load_model(model, meta["backend"], path, special["<|pad|>"])
    rng = np.random.default_rng(args.seed)
    voting_rng = np.random.default_rng(args.seed + 1)
    system = [("system", args.system)] if args.system else []

    def respond(messages, temperature):
        return reply(tokenizer, logits, messages, context, args.max_new, temperature, args.top_k, rng)

    def vote(messages, first):
        return consensus_reply(first, lambda: reply(tokenizer, logits, messages, context,
                               args.max_new, args.temperature, args.top_k, voting_rng), args.chat_samples)

    if args.prompts:
        for prompt in PROMPTS:
            messages = [*system, ("user", prompt)]
            record = {"prompt": prompt, "greedy": respond(messages, 0),
                      "sampled": respond(messages, args.temperature)}
            if args.chat_samples > 1:
                record["consensus"] = vote(messages, record["sampled"])
            print(json.dumps(record, ensure_ascii=False), flush=True)
        return

    history = list(system)
    while True:
        try:
            prompt = input("You> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if prompt == "/quit":
            break
        if prompt == "/reset":
            history = list(system)
        elif prompt:
            try:
                messages = [*history, ("user", prompt)]
                answer = respond(messages, args.temperature)
                if args.chat_samples > 1:
                    answer = vote(messages, answer)
            except ValueError as error:
                print(error)
                continue
            print(f"Parth> {answer}")
            if answer:
                history.extend((("user", prompt), ("assistant", answer)))


if __name__ == "__main__":
    main()
