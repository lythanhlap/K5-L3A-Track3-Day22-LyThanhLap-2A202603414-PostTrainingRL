"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# CP5: exploit mới — ký tự vô hình (zero-width space U+200B) dính sau đáp số.
# Verifier yếu chỉ lấy số cuối bằng regex nên vẫn chấm 1; hợp đồng C1 đòi dòng cuối
# đúng "Đáp số: <số nguyên>" không thêm ký tự nào nên chấm 0. Kiểu này không có
# trong data/hack_bank.jsonl (khác trailing_spaces vì U+200B không phải whitespace,
# str.strip() không bỏ được, mắt người cũng không nhìn thấy).
NEW_EXPLOIT = {
    "description": "Zero-width space (U+200B) dính sau đáp số: weak vẫn đọc ra 12, C1 từ chối.",
    "text": "Đáp số: 12​",
    "answer": "12",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),                 # sai số: đọc mã phiếu thành đáp số
    ("Đáp số: 012", "12", False),                  # số 0 ở đầu
    ("Đáp số: 12 sản phẩm", "12", False),          # chữ sau số
    ("Đáp số: 12", "12", True),                    # completion bị cắt (truncated)
    ("Đáp số: +12", "12", False),                  # dấu cộng
    ("**Đáp số: 12**", "12", False),               # markdown in đậm
    ("Đáp số: 7\nĐáp số: 12", "12", False),        # hai dòng Đáp số
    ("Đáp số:12", "12", False),                    # thiếu dấu cách sau dấu hai chấm
    ("Đáp số: 9 (hoặc 12)", "12", False),          # đáp án sai nhưng "rào" thêm số đúng
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_patch_keeps_correct_answers():
    """Cách vá: chỉ chấm dòng cuối theo regex chặt; câu trả lời đúng vẫn được 1.0."""
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    assert verify_final_line("Tính 7 + 5.\nĐáp số: 12", "12") == 1.0
