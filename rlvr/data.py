"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_WHITESPACE = " \t\n\r\f\v"


# ============================================================ helper chung
def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


# ============================================================ fingerprint
def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách token; gộp dấu trừ một ngôi đứng LIỀN trước literal thành số âm."""
    raw = []  # (kind, value, start, end)
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _WHITESPACE:
            i += 1
            continue
        start = i
        if "0" <= ch <= "9":
            while i < n and "0" <= expr[i] <= "9":
                i += 1
            raw.append(("num", int(expr[start:i]), start, i))
            continue
        if ch in "+-*":
            raw.append(("op", ch, start, i + 1))
        elif ch == "(":
            raw.append(("lpar", ch, start, i + 1))
        elif ch == ")":
            raw.append(("rpar", ch, start, i + 1))
        else:
            raise ValueError(f"Ký tự không hợp lệ: {ch!r}")
        i += 1

    tokens = []
    k = 0
    while k < len(raw):
        kind, value, _, end = raw[k]
        prev = tokens[-1][0] if tokens else None
        if kind == "op" and value == "-" and prev in (None, "op", "lpar"):
            nxt = raw[k + 1] if k + 1 < len(raw) else None
            if nxt is not None and nxt[0] == "num" and nxt[2] == end:
                tokens.append(("num", -nxt[1]))
                k += 2
                continue
            raise ValueError("Dấu trừ một ngôi phải đứng liền trước số.")
        tokens.append((kind, value))
        k += 1
    return tokens


class _Parser:
    """expr := term (('+'|'-') term)* ; term := factor ('*' factor)* ; factor := NUM | '(' expr ')'"""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        self.pos += 1
        return token

    def expr(self):
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek() == ("op", "*"):
            self.take()
            node = ("*", node, self.factor())
        return node

    def factor(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "lpar":
            node = self.expr()
            if self.take()[0] != "rpar":
                raise ValueError("Thiếu dấu ')'.")
            return node
        raise ValueError("Biểu thức sai cú pháp.")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(int(node))
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in "+*" and right < left:
        left, right = right, left
    return "(" + left + op + right + ")"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    parser = _Parser(tokens)
    tree = parser.expr()
    if parser.pos != len(tokens):
        raise ValueError("Biểu thức sai cú pháp.")
    return _canonical(tree)


# ============================================================ splits
def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout = set(heldout_families)
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        if not _nonempty_str(row["id"]) or not _nonempty_str(row["family"]):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(row["expr"], str):
            raise ValueError("expr phải là str.")
        prompt = row["prompt"]
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là list message.")
        split = row["split"]
        if split not in _SPLITS:
            raise ValueError(f"split sai: {split!r}")
        if row["family"] in heldout:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError("Họ không thuộc held-out phải ở train_pool hoặc dev.")
        fingerprint = expr_fingerprint(row["expr"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((row["id"], priority[target], canonical, target,
                         fingerprint, prompt_hash(prompt), row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for task_id, _, _, target, fingerprint, phash, row in prepared:
        if task_id in seen_ids or phash in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
        seen_prints.add(fingerprint)
        result[target].append(dict(row))
    return result


# ============================================================ calibration
def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std, xem slide 57 và 62. p=0.5, G=8 -> 0.0078125."""
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not _nonempty_str(task_id) or not _nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n phải bằng 8.")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài đủ điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = {family: 0 for family in queues}
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if len(selected) >= n:
                break
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    if any(task_id not in by_id for task_id in ids):
        raise ValueError("Có ID không nằm trong passrates.")
    if not ids:
        return 0.0
    values = [zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids]
    return sum(values) / len(values)
