"""Scalar exercises for grouped policy objectives."""

import math


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _sample_std(values: list[float]) -> float:
    """Std mẫu (chia N - 1); một phần tử -> 0."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn.")
    if not isinstance(G, int) or isinstance(G, bool) or G <= 0:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not _is_number(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none.")
    if not rewards:
        return [], 0.0

    batch_std = _sample_std(rewards) if scale == "batch" else 0.0
    advantages, zero_groups, n_groups = [], 0, len(rewards) // G
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        std_for_count = batch_std if scale == "batch" else group_std
        if std_for_count <= 1e-8:
            zero_groups += 1
        if scale == "group":
            denom = group_std + eps
        elif scale == "batch":
            denom = batch_std + eps
        else:
            denom = 1.0
        for r in group:
            advantages.append(0.0 if denom == 0 else (r - mean) / denom)
    return advantages, zero_groups / n_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Surrogate loss của một token. ratio=1.25, adv=1 -> -1.2; ratio=0.75, adv=-1 -> 0.8."""
    if not _is_number(ratio) or ratio < 0:
        raise ValueError("ratio phải hữu hạn và không âm.")
    if not _is_number(adv):
        raise ValueError("adv phải hữu hạn.")
    if not _is_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải hữu hạn và không âm.")
    if eps_high is None:
        eps_high = eps_low
    if not _is_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải hữu hạn và không âm.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Loss gộp. [[-1],[1,1,1]] toàn mask 1 -> GRPO 0.0, DAPO 0.5."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    kept_rows = []
    for losses, marks in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(marks, list) or len(losses) != len(marks):
            raise ValueError("Mỗi hàng phải cùng độ dài.")
        kept = []
        for loss, m in zip(losses, marks):
            if not _is_number(loss):
                raise ValueError("Token loss phải là số hữu hạn.")
            if not isinstance(m, int) or isinstance(m, bool) or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(loss)
        kept_rows.append(kept)
    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        means = [sum(k) / len(k) if k else 0.0 for k in kept_rows]
        return float(sum(means) / len(means))
    total = sum(len(k) for k in kept_rows)
    if total == 0:
        return 0.0
    return float(sum(sum(k) for k in kept_rows) / total)
