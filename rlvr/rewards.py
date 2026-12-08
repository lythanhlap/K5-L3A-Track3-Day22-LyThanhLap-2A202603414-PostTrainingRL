"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _contents(completions) -> list[str]:
    """Lấy content của từng completion hội thoại; sai cấu trúc -> ValueError."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts = []
    for completion in completions:
        if not isinstance(completion, list) or len(completion) != 1:
            raise ValueError("Mỗi completion phải là list gồm một message.")
        message = completion[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Message phải là dict có content kiểu str.")
        texts.append(message["content"])
    return texts


def _check_ids(ids) -> None:
    if not isinstance(ids, list):
        raise ValueError("completion_ids phải là list các list.")
    for token in ids:
        if not _is_int(token) or token < 0:
            raise ValueError("Token ID phải là int không âm.")


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _contents(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là list.")
    if not len(texts) == len(answer) == len(completion_ids):
        raise ValueError("Ba list phải cùng độ dài.")
    for ids in completion_ids:
        _check_ids(ids)

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    eos = set()
    eos_token_id = kwargs.get("eos_token_id")
    if eos_token_id is not None:
        if not _is_int(eos_token_id) or eos_token_id < 0:
            raise ValueError("eos_token_id phải là int không âm.")
        eos.add(eos_token_id)
    eos_token_ids = kwargs.get("eos_token_ids")
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple)):
            raise ValueError("eos_token_ids phải là list.")
        for token in eos_token_ids:
            if not _is_int(token) or token < 0:
                raise ValueError("EOS phải là int không âm.")
            eos.add(token)

    scores = []
    for text, target, ids in zip(texts, answer, completion_ids):
        truncated = len(ids) >= max_len and not any(token in eos for token in ids)
        scores.append(float(verify_final_line(text, target, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Trả 0.1 nếu C1 parse được, 0.0 nếu không. Ví dụ 'Đáp số: -12' được 0.1."""
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _contents(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Phạt mềm theo độ dài. Ví dụ độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0."""
    if not _is_int(max_len) or not _is_int(cache) or not 1 <= cache <= max_len:
        raise ValueError("Cần 1 <= cache <= max_len (int).")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        _check_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length < max_len:
            penalties.append((start - length) / cache)
        else:
            penalties.append(-1.0)
    return penalties
