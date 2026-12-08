"""Integer and final-line verifiers."""

import re

# Số nguyên chuẩn C0: "0" hoặc dấu trừ tùy chọn + chữ số đầu 1-9 (chỉ chữ số ASCII)
_INT_PATTERN = r"(?:0|-?[1-9][0-9]*)"
_INT_RE = re.compile(_INT_PATTERN)
_FINAL_RE = re.compile(r"Đáp số: (" + _INT_PATTERN + r")")
_LABEL = "Đáp số:"


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def _is_canonical_int(value) -> bool:
    return isinstance(value, str) and _INT_RE.fullmatch(value) is not None


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70. Ví dụ 012 so với 12 cho 0.0."""
    if not isinstance(text, str) or not _is_canonical_int(answer):
        return 0.0
    s = text.strip()
    if not _is_canonical_int(s):
        return 0.0
    return 1.0 if s == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73."""
    if not isinstance(text, str):
        return None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    # Chỉ đúng MỘT dòng được bắt đầu bằng nhãn (sau khi bỏ whitespace đầu dòng)
    if sum(1 for line in lines if line.lstrip().startswith(_LABEL)) != 1:
        return None
    match = _FINAL_RE.fullmatch(lines[-1])  # không trim dòng cuối
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73."""
    if not isinstance(text, str) or not isinstance(truncated, bool):
        return 0.0
    if not _is_canonical_int(answer) or truncated:
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def _check_token(value, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} phải là int không âm.")


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for token in completion_ids:
        _check_token(token, "token ID")
    _check_token(eos_token_id, "eos_token_id")
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
