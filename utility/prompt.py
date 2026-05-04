def build_exact_token_prompt(model_name: str, target_tokens: int) -> str:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    base = "Insert interesting prompt what goes here is irrelevant" * (target_tokens // 8 + 16)
    token_ids = tokenizer.encode(base, add_special_tokens=False)

    if len(token_ids) < target_tokens:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        token_ids = token_ids + [pad_id] * (target_tokens - len(token_ids))
    else:
        token_ids = token_ids[:target_tokens]

    return tokenizer.decode(token_ids, skip_special_tokens=True)
