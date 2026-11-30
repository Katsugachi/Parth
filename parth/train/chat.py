SFT = "assistant-sft-v1"
TARGET = 1 << 15
ROLES = {"system", "user", "assistant"}


def special_ids(tokenizer):
    tokens = ["<|bos|>", "<|eos|>", "<|pad|>", *(f"<|{role}|>" for role in sorted(ROLES))]
    ids = {token: tokenizer.token_to_id(token) for token in tokens}
    if any(value is None for value in ids.values()) or len(set(ids.values())) != len(ids):
        raise ValueError("tokenizer is missing distinct Parth chat tokens")
    return ids


def chat_tokens(tokenizer, messages, *, generate=False):
    special = special_ids(tokenizer)
    ids = [special["<|bos|>"]]
    supervised = [False]
    expected = "user"
    for i, (role, content) in enumerate(messages):
        if (role != expected and not (i == 0 and role == "system")) or not content.strip():
            raise ValueError("expected nonempty alternating user/assistant turns, with optional initial system")
        if any(token in content for token in special):
            raise ValueError("chat content contains a reserved template token")
        body = tokenizer.encode(content.strip(), add_special_tokens=False).ids
        ids.extend((special[f"<|{role}|>"], *body, special["<|eos|>"]))
        supervised.extend([False, *([role == "assistant"] * (len(body) + 1))])
        if role != "system":
            expected = "assistant" if role == "user" else "user"
    if not messages or messages[-1][0] != ("user" if generate else "assistant"):
        raise ValueError("chat must end in a user prompt for generation or an assistant reply for SFT")
    if generate:
        ids.append(special["<|assistant|>"])
        supervised.append(False)
    return ids, supervised
