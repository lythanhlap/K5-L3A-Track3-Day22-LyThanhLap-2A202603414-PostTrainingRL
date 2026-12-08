"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _check_tol(tol) -> None:
    if not _is_number(tol) or tol < 0:
        raise ValueError("tol phải hữu hạn và không âm.")


def _check_rewards(rewards) -> None:
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards phải là list có ít nhất 2 phần tử.")
    if not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là số hữu hạn (không nhận bool).")


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """True nếu max - min > tol. [1, 0, 0, 1] -> True, [1, 1, 1, 1] -> False."""
    _check_rewards(rewards)
    _check_tol(tol)
    return max(rewards) - min(rewards) > tol


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh."""

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        for value, label in ((need, "need"), (max_rounds, "max_rounds")):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label} phải là int dương.")
        _check_tol(tol)
        self.need = need
        self.max_rounds = max_rounds
        self.tol = tol
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward các nhóm của một vòng, trả chỉ số toàn cục của nhóm được giữ."""
        if self.done():
            raise RuntimeError("Sampler đã done, không nhận thêm vòng.")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list.")
        signals = [is_signal_group(group, self.tol) for group in group_rewards]  # kiểm hết trước
        kept_now = []
        for position, signal in enumerate(signals):
            index = self.groups_generated + position
            if signal:
                if len(self._kept) < self.need:
                    self._kept.append(index)
                    kept_now.append(index)
            else:
                self._spare.append(index)
        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_now

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True."""
        if not self.done():
            raise RuntimeError("Chưa done, chưa thể take.")
        kept = list(self._kept[:self.need])
        filled = list(self._spare[:self.need - len(kept)])
        return {
            "kept": kept,
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(kept) / self.need,
        }
