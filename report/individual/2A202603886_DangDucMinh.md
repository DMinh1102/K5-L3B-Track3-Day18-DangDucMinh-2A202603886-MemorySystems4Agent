# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đặng Đức Minh
- MSSV: 2A202603886
- Link repo và commit code đã chạy: https://github.com/DMinh1102/K5-L3B-Track3-Day18-DangDucMinh-2A202603886-MemorySystems4Agent (base commit: `670d02f09a6def8ca7ea6bb5e8c42b8af8f2119b`)
- Python, hệ điều hành, lệnh cài đặt và chạy:
  - Python 3.13.14 (`.venv`), Windows
  - Cài đặt: `python -m pip install -r lab/config/requirements.txt`
  - Kiểm tra:
    - `python lab/tools/check_frozen.py`
    - `python lab/tools/test_lab.py lab/tests/autograder -q`
    - `python lab/tools/test_lab.py lab/tests/student -q`
    - `python lab/src/benchmark.py`

---

## Thiết kế CP1–CP3

1. **Ba lớp memory tách biệt:**
   - **Within-session recent messages:** `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo hay đọc `User.md`. `AdvancedAgent` (`lab/src/agent_advanced.py`) dùng `CompactMemoryManager` (`lab/src/memory_store.py`) với `keep_messages` để giữ nguyên văn các lượt gần nhất.
   - **Persistent `User.md`:** `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới `<state_dir>/profiles/<safe_id>/User.md`. Hàm `_sanitize_user_id` từ chối `..`, `/`, `\`, `:` bằng `ValueError`, chuẩn hóa ký tự đặc biệt kèm hash 8 ký tự để tránh đụng độ giữa hai user hợp lệ, và kiểm tra `resolved.is_relative_to(root_dir.resolve())`. Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện), `file_size`, `read_facts`, và `upsert_facts`.
   - **Compact memory:** `CompactMemoryManager` theo dõi tổng token (`estimate_tokens(summary) + sum(estimate_tokens(m["content"]))`) theo từng thread cô lập (`f"{user_id}::{thread_id}"` trong `AdvancedAgent`). Khi vượt `threshold_tokens` và số message > `keep_messages`, các tin nhắn cũ được gộp cùng `summary` cũ (giữ lại các `Facts` ổn định và cửa sổ `History` rút gọn tối đa 90 ký tự/mẩu), giữ nguyên `keep_messages` cuối cùng và tăng `compactions` lên 1.

2. **Estimator dùng chung:**
   - `estimate_tokens(text)` trả `0` nếu chuỗi rỗng hoặc chỉ có khoảng trắng; ngược lại trả `max(1, (len(stripped) + 3) // 4)`. Cả `BaselineAgent`, `AdvancedAgent`, `CompactMemoryManager` và `benchmark.py` dùng chung hàm này.

3. **Trích xuất fact, xử lý correction và nhiễu:**
   - `extract_profile_updates(message)` tách câu qua `vi_text.split_sentences`, loại bỏ câu hỏi và câu yêu cầu nhắc lại (`_is_question`, `_RECALL_REQUEST_MARKERS`) để không ghi đè hồ sơ bằng câu hỏi.
   - **Correction:** `location` (dùng `vi_text.find_known_locations`) và `profession` kiểm tra ngữ cảnh trước/sau vị trí khớp để bỏ qua mệnh đề phủ định (`"không còn ở"`, `"không còn làm"`, `"chứ không"`, `"từ ... sang ..."`), chỉ lấy giá trị mới và ghi đè key tương ứng trong `User.md`. Các field tích lũy như `interests` và `response_style` được gộp không trùng lặp.
   - **Nhiễu:** Loại bỏ địa điểm đi họp/công tác (`"chỉ là nơi đi họp"`, `"bay ra họp"`) và nghề nghiệp nói đùa (`"chỉ là câu đùa"`), cũng như tên thú cưng (`"corgi tên Bơ"`) khỏi `name`.

---

## Hai bảng benchmark CP4

Log gốc được lưu tại `lab/results/benchmark.txt`.

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2427 | 11275 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2759 | 24235 | 1.00 | 4.93 | 669 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2577 | 21318 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2747 | 9626 | 1.00 | 4.83 | 778 | 9 |

### Định nghĩa phép đo & tính lặp lại
- **Công thức `heuristic_quality` (0–5) trong `lab/src/benchmark.py`:**
  - `3.5 * recall_points(answer, expected)` (0.0 – 3.5 điểm)
  - `+0.5` nếu `answer.strip()` khác rỗng
  - `+0.5` nếu độ dài gọn gàng (`5 <= len <= 300`)
  - `+0.5` nếu `recall_points == 1.0`
  - **Giới hạn:** Đây là heuristic dựa trên so khớp chuỗi và độ dài trong mô phỏng offline, không đánh giá ngữ nghĩa sâu, văn phong tự nhiên hay khả năng suy luận của LLM thật.
- **Chuẩn hóa recall:** `unicodedata.normalize("NFC", text).casefold()`; đủ tất cả chuỗi kỳ vọng = `1.0`, một phần = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Phạm vi cộng:** Cộng toàn bộ các lượt training và mọi lượt recall (mỗi câu recall chạy trên một thread mới riêng). Mỗi suite dùng `tempfile.TemporaryDirectory()` + `dataclasses.replace` trên `state_dir` nên bắt đầu sạch và cho kết quả lặp lại 100% giữa các lần chạy.

---

## Phân tích và test CP5

1. **Trade-off ngắn hạn vs. dài hạn:**
   - Ở **Standard** (các hội thoại ngắn 10–11 lượt, không chạm ngưỡng `compact_threshold_tokens=600`), `Advanced` xử lý `24,235` prompt tokens so với `11,275` của `Baseline` (~2.15×) vì mỗi lượt đều nạp thêm `User.md` vào prompt context. Đổi lại, cross-session recall tăng từ `0.00` lên `1.00`.
   - Ở **Long-Context Stress** (16 lượt rất dài), `Baseline` phải mang toàn bộ lịch sử qua từng lượt (`21,318` prompt tokens), trong khi `Advanced` kích hoạt **9 lần compact**, giảm prompt load xuống còn `9,626` tokens (~54.8% mức giảm) mà vẫn giữ recall `1.00`.
   - **Memory growth:** `Baseline` = `0` bytes; `Advanced` tăng `669` bytes (Standard) và `778` bytes (Stress). Về lâu dài, `User.md` tăng theo số fact mới nếu không có cơ chế gộp/decay.

2. **Bốn test cá nhân và kiểm chứng:**
   - `lab/tests/student/test_agents.py` kiểm tra: (1) `UserProfileStore` read/write/edit một lần & tách user; (2) `CompactMemoryManager` kích hoạt compact, giữ `keep_messages` và bảo toàn fact sớm; (3) `AdvancedAgent` nhớ qua instance mới và cập nhật correction/bỏ nhiễu trong khi `BaselineAgent` quên; (4) `AdvancedAgent` giảm prompt load so với `BaselineAgent` trên thread dài.
   - Log kiểm chứng: `lab/results/pytest-core.txt` (27 passed), `lab/results/pytest-student.txt` (4 passed), toàn bộ suite `test_lab.py -q` (51 passed), `check_frozen.py` (`FROZEN OK: 39/39`).
   - **Lỗi đã phát hiện và sửa:** Ban đầu các câu yêu cầu nhắc lại kết thúc bằng dấu chấm (không có `?`, ví dụ `"Nhắc lại style trả lời..."`) không bị `_is_question()` lọc, khiến `extract_profile_updates()` ghi đè giá trị rác vào `User.md` (`favorite_drink: gì`). Sau khi bổ sung `_RECALL_REQUEST_MARKERS` vào `_is_question()`, chặn tên thú cưng (`"corgi tên Bơ"`) khỏi `_extract_name`, và gộp tích lũy `response_style`, recall tăng từ `0.68`/`0.50` lên `1.00`/`1.00`.

---

## Bonus và tự đánh giá

- **B1 — Confidence threshold (+3/3):**
  - `extract_profile_updates_with_confidence()` chấm điểm tin cậy `[0, 1]` cho từng câu (mặc định `0.90`, nhấn mạnh/đính chính `0.95`, có từ ngữ do dự như `"có lẽ"`, `"hình như"`, `"đang cân nhắc"` bị trừ `0.35` còn `0.55`). `AdvancedAgent._reply_offline` chỉ ghi fact vào `User.md` khi `conf >= config.confidence_threshold` (mặc định `0.7`).
  - **Đối chứng (`test_b1_confidence_threshold_filters_hedged_facts` trong `lab/tests/student/test_bonus.py`):** Với câu `"Có lẽ mình sẽ chuyển sang sống ở Cần Thơ."` (confidence `0.55`), ở ngưỡng `0.7` fact cũ `"Huế"` được giữ nguyên và `"Cần Thơ"` bị chặn; khi hạ ngưỡng xuống `0.5`, `"Cần Thơ"` được ghi vào `User.md`.
- **B2 — Memory decay có kiểm soát (+3/3):**
  - `UserProfileStore` lưu `memory_meta.json` (`last_turn`, `access_count`) khi `AdvancedAgent` bật `decay_ttl_turns` (mặc định `None` để không ảnh hưởng 100 điểm core). Mỗi lượt, các fact quá hạn `ttl_turns + min(access_count - 1, 3) * 2` bị `prune_decayed_facts()` loại bỏ; fact được hỏi lại qua `touch_facts()` được gia hạn và tăng `access_count`.
  - **Đối chứng (`test_b2_controlled_memory_decay_prunes_unreinforced_facts`):** Với `decay_ttl_turns=3`, fact được nhắc lại (`name: Minh Anh`) tồn tại qua lượt 6, trong khi fact không được dùng (`favorite_drink: matcha`) bị loại bỏ và `memory_file_size` giảm xuống.
  - **Rủi ro:** Nếu `ttl_turns` quá nhỏ, các fact ổn định nhưng ít được nhắc lại (như tên hoặc thú cưng) có thể bị quên dù vẫn còn đúng.
- **B3 — Live mode (+4/4):**
  - Triển khai `_maybe_build_langchain_agent()` và `_reply_live()` trong cả `BaselineAgent` và `AdvancedAgent` dùng `build_chat_model(self.config.model)` (`langchain.agents.create_agent` + `InMemorySaver`), đọc `input_tokens_from_usage()` từ metadata của provider. Core offline (`force_offline=True`) vẫn chạy hoàn toàn không cần API key.
  - **Đối chứng offline vs. live (`gemini` / `gemini-2.5-flash`, log đã bỏ secret tại `lab/results/live-gemini.txt`):**
    - Offline: `Baseline` quên ở thread mới (`18` prompt tokens), `Advanced` nhớ `Minh`, `Huế` (`31` prompt tokens).
    - Live: `Baseline` trả lời tự nhiên rằng phiên mới chưa có thông tin (`48` input tokens thật từ Gemini), `Advanced` nhớ chính xác `Minh`, `Huế` và nêu rõ các thông tin còn thiếu (`85` input tokens thật từ Gemini).
  - **Chi phí & rủi ro:** Gọi LLM thật tốn chi phí API/latency và có rủi ro lộ secret nếu commit `.env` hoặc log thô, đồng thời kết quả không còn xác định 100% như mô phỏng offline.
- **Tự đánh giá:**
  - **Phần bắt buộc (C1–C10):** `100/100` (sau khi điền họ tên/MSSV/commit và đổi tên file).
  - **Phần bonus (B1–B3):** `10/10` (`B1 +3`, `B2 +3`, `B3 +4`).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI & phần hỗ trợ:** Sử dụng Antigravity (Gemini 4 Hydrogen) hỗ trợ đọc hiểu đề bài, gợi ý và triển khai code cho `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, các test cá nhân (`test_agents.py`, `test_bonus.py`) và cấu hình live mode Gemini; tự kiểm chứng toàn bộ bằng `python lab/tools/check_frozen.py` (`39/39`), `python lab/tools/test_lab.py -q` (`53 passed`), `python lab/src/benchmark.py` (hai lần cho kết quả lặp lại) và đối chiếu offline vs. live trong `lab/results/live-gemini.txt`.
- **Tài liệu tham khảo:** Tài liệu đề bài (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`).
- **Khó khăn & quyết định:** Thiết kế bộ trích xuất rule-based tiếng Việt xử lý được đính chính và nhiễu mà không hardcode câu chữ dataset, đồng thời giữ `summary` sau nhiều lần compact luôn ngắn hơn lịch sử gốc nhưng không làm rơi fact sớm.
