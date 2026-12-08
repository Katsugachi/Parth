import argparse
import json
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from parth.data.shards import sha256_file
from parth.train.local_checkpoint import read_checkpoint
from parth.train.throughput import Decoder


def llama_state(state, model):
    embeddings = state["embed.weight"]
    result = {"model.embed_tokens.weight": embeddings, "lm_head.weight": embeddings,
              "model.norm.weight": state["final_norm.weight"]}
    for layer in range(model.layers):
        source = f"blocks.{layer}."
        target = f"model.layers.{layer}."
        for key, tensor in zip(("q", "k", "v"), state[source + "qkv.weight"].split(model.qkv_widths), strict=True):
            result[target + f"self_attn.{key}_proj.weight"] = tensor
        for key, tensor in zip(("gate", "up"), state[source + "gate_up.weight"].chunk(2), strict=True):
            result[target + f"mlp.{key}_proj.weight"] = tensor
        for old, new in (("out", "self_attn.o_proj"), ("down", "mlp.down_proj"),
                         ("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm")):
            result[target + new + ".weight"] = state[source + old + ".weight"]
    return result


def export_checkpoint(checkpoint, tokenizer_path, output):
    metadata, checkpoint_path = read_checkpoint(checkpoint)
    if metadata["backend"] != "cuda":
        raise ValueError("convert a TPU checkpoint to CUDA before exporting")
    if sha256_file(checkpoint_path) != metadata["sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    if sha256_file(tokenizer_path) != metadata["data"]["tokenizer"]:
        raise ValueError("tokenizer checksum mismatch")
    model = Decoder(**metadata["model"])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path), model_max_length=model.length,
        bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>",
        additional_special_tokens=["<|system|>", "<|user|>", "<|assistant|>"],
    )
    if len(tokenizer) != model.vocab or tokenizer.vocab_size != model.vocab:
        raise ValueError("tokenizer vocabulary does not match the checkpoint")
    config = LlamaConfig(
        vocab_size=model.vocab, hidden_size=model.width, intermediate_size=model.intermediate,
        num_hidden_layers=model.layers, num_attention_heads=model.heads, num_key_value_heads=model.key_value_heads,
        max_position_embeddings=model.length, rms_norm_eps=1e-5, rope_theta=10000.0,
        tie_word_embeddings=True, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)["model"]
    hf = LlamaForCausalLM(config)
    hf.load_state_dict(llama_state(weights, model), strict=True)
    if sum(p.numel() for p in hf.parameters()) != model.parameters:
        raise ValueError("exported parameter count does not match the checkpoint")
    output.mkdir()
    hf.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / "parth_checkpoint.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Export a native CUDA Parth checkpoint for Hugging Face evaluation.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
