"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Ước lượng pass@k. Ví dụ n=4, c=2, k=2 cho 5/6."""
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), bootstrap ghép cặp phân tầng theo họ."""
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID, ít nhất một ID.")
    for task_id in ids:
        if not _nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        if not _is_number(a[task_id]) or not _is_number(b[task_id]):
            raise ValueError("Giá trị a, b phải là số hữu hạn.")
        if not _nonempty_str(families[task_id]):
            raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    delta = {task_id: a[task_id] - b[task_id] for task_id in ids}
    groups: dict[str, list[str]] = {}
    for task_id in sorted(ids):
        groups.setdefault(families[task_id], []).append(task_id)
    ordered = [groups[family] for family in sorted(groups)]
    total_n = len(ids)

    point = sum(delta[task_id] for group in ordered for task_id in group) / total_n
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        total = 0.0
        for group in ordered:
            m = len(group)
            for _ in range(m):
                total += delta[group[rng.randrange(m)]]
        means.append(total / total_n)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in _ROW_STR:
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng.")
    for key in _ROW_BOOL:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _stats(rows: list[dict], k_list) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    result = {}
    for k in k_list:
        values = []
        for task_rows in by_id.values():
            sampled = [r for r in task_rows if not r["greedy"]]
            values.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        result[f"pass_at_{k}"] = sum(values) / len(values)
    greedy = [r for r in rows if r["greedy"]]
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy) / len(greedy)
    result["format_rate"] = sum(r["formatted"] for r in rows) / len(rows)
    result["truncation_rate"] = sum(r["truncated"] for r in rows) / len(rows)
    result["mean_length"] = sum(r["length"] for r in rows) / len(rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int.")
    k_list = list(k_list)
    if not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải gồm int dương, không trùng.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        _validate_row(row)
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for task_rows in pairs.values():
        if len({r["family"] for r in task_rows}) != 1:
            raise ValueError("Mỗi cặp checkpoint và id chỉ thuộc một họ.")
        indices = [r["sample_idx"] for r in task_rows]
        if len(set(indices)) != len(indices):
            raise ValueError("Trùng sample_idx trong một cặp.")
        sampled = sum(1 for r in task_rows if not r["greedy"])
        greedy = sum(1 for r in task_rows if r["greedy"])
        if sampled < 1 or greedy != 1:
            raise ValueError("Mỗi cặp cần ít nhất một mẫu thường và đúng một greedy.")
        if any(k > sampled for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường.")

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)
    summary = {}
    for checkpoint in sorted(by_checkpoint):
        ck_rows = by_checkpoint[checkpoint]
        entry = _stats(ck_rows, k_list)
        by_family: dict[str, list[dict]] = {}
        for row in ck_rows:
            by_family.setdefault(row["family"], []).append(row)
        entry["by_family"] = {family: _stats(by_family[family], k_list) for family in sorted(by_family)}
        summary[checkpoint] = entry
    return summary
