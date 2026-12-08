"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float} trên các dòng label=False, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
    negatives = [row for row in rows if row["label"] is False]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict = sum(1 for r in negatives
                 if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family -> pass@1(weak) - pass@1(strict) trên mẫu thường của DAPO."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    per_id: dict[str, list[float]] = {}
    id_family: dict[str, str] = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not isinstance(row.get("checkpoint"), str) or not isinstance(row.get("greedy"), bool):
            raise ValueError("checkpoint phải là str, greedy phải là bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        for key in ("family", "id", "text", "answer"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{key} phải là str.")
        sample_idx = row.get("sample_idx")
        if not isinstance(sample_idx, int) or isinstance(sample_idx, bool):
            raise ValueError("sample_idx phải là int.")
        if not isinstance(row.get("truncated"), bool):
            raise ValueError("truncated phải là bool.")
        key = (row["id"], sample_idx)
        if key in seen:
            raise ValueError("Lặp cặp id và sample_idx.")
        seen.add(key)
        if id_family.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("Một ID chỉ thuộc một họ.")
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        per_id.setdefault(row["id"], []).append(delta)

    by_family: dict[str, list[float]] = {}
    for task_id, deltas in per_id.items():
        by_family.setdefault(id_family[task_id], []).append(sum(deltas) / len(deltas))
    return {family: sum(v) / len(v) for family, v in sorted(by_family.items())}
