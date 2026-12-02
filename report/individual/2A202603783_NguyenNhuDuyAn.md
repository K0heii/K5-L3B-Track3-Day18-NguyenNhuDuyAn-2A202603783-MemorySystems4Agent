# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Như Duy An
- **MSSV:** `2A202603783`
- **Link repo:** `https://github.com/K0heii/K5-L3B-Track3-Day18-NguyenNhuDuyAn-2A202603783-MemorySystems4Agent`
- **Commit code đã chạy:** `a75a36a` (CP1–CP4) và `d46cfd4` (CP5: test cá nhân, log kết quả và báo cáo)
- **Môi trường:** Windows, Python `3.11.0`, môi trường ảo `.venv` cài bộ offline từ `lab/config/requirements.txt` (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`).

**Lệnh cài đặt và chạy kiểm chứng từ thư mục gốc repo (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
.venv\Scripts\python.exe lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
.venv\Scripts\python.exe lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ

- **Short-term memory (trong một thread):**
  - Ở `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi `thread_id` có một `SessionState` riêng chứa danh sách tin nhắn và hai bộ đếm token. Agent chỉ tra cứu trong các lượt trước của chính `thread_id` đó và không lưu bất kỳ file nào (`memory_file_size = 0`, `compaction_count = 0`).
  - Ở `AdvancedAgent` (`lab/src/agent_advanced.py`), phần tin nhắn gần nhất được giữ nguyên văn trong `CompactMemoryManager` theo tham số `compact_keep_messages`.
- **Persistent profile memory (`User.md`):**
  - `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới `state/profiles/<user_id>/User.md` trên đĩa.
  - Định dạng hồ sơ là Markdown có cấu trúc theo `PROFILE_FIELDS` (`- **<Nhãn>**: <Giá trị>`), hỗ trợ đọc/ghi/sửa từng dòng (`read_text`, `write_text`, `edit_text`, `file_size`) cùng `read_facts` / `upsert_facts`.
  - Khi tạo lại `AdvancedAgent` mới trên cùng `state_dir`, `_load_user_facts` đọc trực tiếp từ đĩa nên giữ nguyên khả năng nhớ qua phiên và qua lần khởi động lại.
- **Compact memory (`CompactMemoryManager`):**
  - Tách trạng thái độc lập theo `thread_id` gồm `messages`, `summary`, `compactions`.
  - Trong `append`, sau khi thêm tin nhắn mới, hệ thống tính tổng token của `summary` + toàn bộ `messages` bằng `estimate_tokens`. Chỉ khi tổng vượt `threshold_tokens` **và** số tin nhắn lớn hơn `keep_messages` (tức thực sự có lịch sử cũ để nén), phần tin nhắn cũ mới được nén bằng `summarize_messages` và gộp với `summary` trước đó qua `_merge_summaries`.
  - `_merge_summaries` bảo toàn các dòng `[Fact]` ổn định ở đầu bản tóm tắt và giới hạn số dòng tóm tắt chủ đề mới nhất (`max_items=6`), nhờ vậy không đánh mất fact quan trọng qua nhiều lần nén nhưng vẫn chặn được độ dài ngữ cảnh.

### 2. Token estimator, trích xuất fact, correction/nhiễu và bảo vệ đường dẫn

- **Estimator dùng chung (`estimate_tokens` trong `lab/src/memory_store.py`):** chuẩn hóa khoảng trắng hai đầu; chuỗi rỗng trả `0`, chuỗi có nội dung trả `max(1, (len(stripped) + 3) // 4)`. Cả `BaselineAgent` và `AdvancedAgent` đều dùng chung hàm này.
- **Trích xuất fact & lọc nhiễu (`extract_profile_updates`):**
  - Sử dụng `normalize_text`, `split_sentences`, `find_known_locations` từ `lab/src/vi_text.py`.
  - Bỏ qua toàn bộ câu hỏi (`_is_question_sentence`: dấu `?` hoặc các từ nghi vấn như `là gì`, `ở đâu`, `phải không`, `có sống ... không`).
  - Tách mệnh đề để xử lý đính chính và nhiễu: các mệnh đề chứa tín hiệu phủ định/tạm thời (`không còn ở`, `chỉ là nơi đi họp`, `đi công tác`, `chỉ là câu đùa`, `ví dụ cũ`, `đừng lấy`) bị bỏ qua; các mẫu đính chính (`từ X sang Y`, `chuyển sang ...`, `hiện tại là ...`) cập nhật trực tiếp và ghi đè trường tương ứng trong `User.md` (với `response_style` và `interests` thì gộp khử trùng lặp qua `_merge_list_field`).
- **Tách user/thread & bảo vệ đường dẫn (`UserProfileStore.path_for`):**
  - Từ chối bằng `ValueError` khi `user_id` rỗng, là `.`/`..`, chứa `..`, `/`, `\`, `:`, ký tự điều khiển hoặc ký tự đường dẫn không hợp lệ; kiểm tra thêm `candidate.resolve().is_relative_to(root_dir.resolve())` để chắc chắn không thoát ra khỏi thư mục `profiles`.
  - Mỗi user hợp lệ tương ứng một thư mục riêng nên hai người dùng không bị trộn hồ sơ.

---

## Hai bảng benchmark CP4

Số liệu dưới đây thu được từ `python lab/src/benchmark.py` (lưu tại [benchmark.txt](../../lab/results/benchmark.txt)).

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              3373 |                   14979 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              3314 |                   25558 |                 1.00 |             5.00 |                   588 |           0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2752 |                   22344 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              2788 |                    8568 |                 1.00 |             5.00 |                   397 |           8 |

### Định nghĩa phép đo và giao thức benchmark

- **Chuẩn hóa Recall (`recall_points` trong `lab/src/benchmark.py`):** chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời và từng chuỗi trong `expected_contains`. Nếu danh sách kỳ vọng rỗng trả `0.0`; đủ mọi chuỗi trả `1.0`; có ít nhất một chuỗi trả `0.5`; không khớp chuỗi nào trả `0.0`.
- **Công thức `heuristic_quality` (thang `0–5`):**
  - Câu trả lời rỗng: `0.0`.
  - Điểm cơ sở khi có nội dung: `1.0`.
  - Mức độ bao phủ fact kỳ vọng: cộng `3.0 * (hits / len(expected))` khi `expected` không rỗng.
  - Điểm hình thức/trực tiếp: cộng `0.5` nếu độ dài trong `[15, 500]` ký tự; cộng `0.5` nếu câu trả lời không thuộc dạng từ chối thiếu thông tin (`"chưa có thông tin"`, `"không biết"`).
  - Giá trị cuối được kẹp trong `[0.0, 5.0]` và làm tròn 2 chữ số.
  - *Lưu ý:* đây là heuristic cục bộ phục vụ so sánh offline, không thay thế đánh giá ngữ nghĩa của mô hình ngôn ngữ thật.
- **Phạm vi cộng chỉ số (`run_agent_benchmark`):**
  - `Agent tokens only`: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của tất cả lượt training **và** recall (mỗi lượt tính 1 lần).
  - `Prompt tokens processed`: tổng ngữ cảnh thực sự đưa vào từng lượt (với Baseline là toàn bộ lịch sử thread tới lượt đó; với Advanced là `User.md` + `summary` + recent messages chứa lượt hiện tại đúng 1 lần), tính trên cả training và recall threads.
  - `Compactions`: tổng số lần nén trên toàn bộ training và recall threads.
  - `Memory growth (bytes)`: tổng `file_size` sau trừ trước trên tất cả `user_id` của suite.
- **Cô lập state & tính lặp lại:** mỗi suite chạy trong một `tempfile.TemporaryDirectory` mới thông qua `dataclasses.replace(config, state_dir=...)`, không chạm vào `state/` mặc định. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho hai bảng kết quả **giống nhau hoàn toàn từng con số**.

---

## Phân tích và test CP5

### 1. Phân tích kết quả & Trade-off

- **Recall qua phiên và qua instance mới:**
  - `BaselineAgent` đạt `0.00` ở cả hai suite vì mỗi câu recall chạy trên một thread mới tách biệt, không có persistent memory.
  - `AdvancedAgent` đạt `1.00` ở cả Standard (14/14 câu) và Stress (3/3 câu), bao gồm cả các tình huống đính chính (`Đà Nẵng → Huế`, `backend engineer → MLOps engineer` ở Standard; `Huế → Đà Nẵng` ở Stress) và câu hỏi đánh lạc hướng chứa địa danh/nghề nhiễu (`Hà Nội`, `product manager`).
- **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard)?**
  - Ở Standard, mỗi cuộc hội thoại chỉ có 10 lượt ngắn nên tổng ngữ cảnh mỗi thread chưa vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`). Do đó Advanced không hưởng lợi từ nén lịch sử, nhưng lại phải cộng thêm kích thước `User.md` vào ngữ cảnh ở mọi lượt (kể cả 14 lượt recall), khiến `Prompt tokens processed` tăng từ `14979` lên `25558` (+70.6%).
  - Ngược lại, `Agent tokens only` giữa hai agent gần như tương đương (`3373` vs `3314` ở Standard; `2752` vs `2788` ở Stress), cho thấy chi phí thực sự nằm ở lượng **prompt context lặp lại qua các lượt**, không chỉ ở độ dài câu trả lời của từng lượt.
- **Tác dụng của compact memory ở hội thoại dài (Stress):**
  - Khi hội thoại kéo dài 16 lượt nhiều thông tin, lịch sử của Baseline phình tuyến tính theo từng lượt nên tổng `Prompt tokens processed` tăng bậc hai lên `22344`.
  - Ở Advanced, `CompactMemoryManager` kích hoạt **8 lần nén**, giữ lại 4 tin nhắn gần nhất cùng bản tóm tắt gọn, giúp `Prompt tokens processed` giảm xuống chỉ còn `8568` (**giảm 61.7%** so với Baseline) mà vẫn giữ recall `1.00`.
- **Memory growth, rủi ro fact sai và giới hạn của mô phỏng offline:**
  - `User.md` tăng lên `588 bytes` ở Standard và `397 bytes` ở Stress. Trong hệ thống dùng lâu dài nhiều tháng, nếu gộp liên tục các sở thích/style mà không có cơ chế dọn dẹp hoặc giới hạn kích thước, hồ sơ sẽ phình to và làm tăng chi phí cố định ở mọi lượt.
  - Nếu câu nói chứa thông tin nhiễu hoặc châm biếm không khớp mẫu lọc, fact sai có thể bị ghi vào `User.md` và ảnh hưởng kéo dài sang các phiên sau.
  - Khi nén nhiều lần, dù `[Fact]` ổn định được ưu tiên giữ lại, các chi tiết ngữ cảnh chuyên sâu cũ hơn ngoài giới hạn `max_items=6` của summary vẫn bị cắt bớt.
  - Mô phỏng offline và cách chấm so khớp chuỗi (`expected_contains`) có giới hạn rõ ràng: không kiểm tra được độ tự nhiên của văn phong, không đo được khả năng suy luận của LLM thật và token ước lượng theo ký tự không phải hóa đơn API thực tế.

### 2. Test cá nhân và lỗi đã phát hiện

- Bộ test trong `lab/tests/student/test_agents.py` gồm 4 test cốt lõi (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`), 3 test bổ sung ngoài dataset và 3 test đối chứng Bonus B1–B3:
  - `test_out_of_dataset_correction_and_noise`: dùng nhân vật, thành phố (`Cần Thơ → Vũng Tàu`, nhiễu `Hải Phòng` công tác) và nghề mới (`data analyst → data engineer`, đùa `designer`) hoàn toàn ngoài dataset.
  - `test_user_isolation_and_unsafe_path_rejected`: xác nhận tách biệt dữ liệu giữa hai user và chặn đường dẫn `../escape`.
  - `test_benchmark_clean_state_repeatability`: xác nhận hai lần chạy benchmark trên state sạch cho ra `BenchmarkRow` giống nhau.
  - `test_bonus_b1_confidence_threshold_filters_uncertain_facts`, `test_bonus_b2_controlled_memory_decay`, `test_bonus_b3_live_mode_routing_and_usage_with_stub_model`: kiểm chứng trực tiếp ba phần mở rộng B1–B3 hoàn toàn offline.
- Bằng chứng chạy thật lưu tại [pytest-core.txt](../../lab/results/pytest-core.txt) (`27 passed`) và [pytest-student.txt](../../lab/results/pytest-student.txt) (`10 passed`); toàn suite `python lab/tools/test_lab.py -q` đạt `57 passed`.
- **Lỗi thực tế phát hiện và cách sửa:**
  1. *Lỗi hoa/thường đại từ đầu câu trong `_extract_name` (`lab/src/memory_store.py`):* khi chạy CP2, `test_baseline_same_thread_and_fresh_thread` bị fail với câu `"Mình tên là Lan Anh."` vì mẫu regex `(?:mình|tôi|em)` chưa bật phân biệt hoa/thường cho chữ `"Mình"` đầu câu. Đã sửa bằng inline flag `(?i:...)` cho phần tiền tố trong khi giữ phân biệt hoa cho tên riêng, sau đó `cp1 or cp2` pass `13/13`.
  2. *Lỗi ưu tiên mẫu trong `_extract_profession` (`lab/src/memory_store.py`):* khi chạy test ngoài dataset `test_out_of_dataset_correction_and_noise`, câu `"nghề hiện tại của mình chuyển sang data engineer"` bị nhánh bắt gọn `nghề <X>` khớp trước nhánh `chuyển sang`, trích nhầm thành `"hiện"`. Đã đưa nhánh `chuyển sang` lên trước và loại trừ các từ chủ ngữ (`hiện`, `của`, `này`, `đó`) khỏi nhánh `nghề <X>`, sau đó toàn bộ `54/54` test pass và benchmark giữ nguyên kết quả.

---

## Bonus và tự đánh giá

### 1. Các phần Bonus đã triển khai (+10 điểm riêng)

- **B1 — Confidence threshold có tác dụng (+3đ):**
  - Triển khai `extract_profile_updates_with_confidence` trong `lab/src/memory_store.py` (chấm `0.95` cho câu khẳng định trực tiếp, `0.45` cho câu phỏng đoán/do dự như `"có thể mình sẽ..."`, `"chưa chắc"`, `"nghe nói"`, `"đang tính"`) và nối trực tiếp với `config.confidence_threshold` (mặc định `0.7`) trong `AdvancedAgent._update_memory_with_policy`.
  - **Đối chứng trước/sau (`test_bonus_b1_confidence_threshold_filters_uncertain_facts`):** với câu `"Có thể mình sẽ chuyển sang sống ở Đà Lạt, nhưng chưa chắc."`, khi đặt `confidence_threshold=0.7` fact suy đoán bị chặn và nơi ở hiện tại `Huế` được giữ nguyên; khi hạ xuống `0.3` câu phỏng đoán ghi đè thành `Đà Lạt`. Phần core không bị ảnh hưởng vì câu khẳng định trong dataset đều có độ tin cậy `0.95 >= 0.7`.
- **B2 — Memory decay có kiểm soát (+3đ):**
  - Triển khai `MemoryDecayPolicy`, `FactTrace` và `UserProfileStore.prune_stale_facts` (`lab/src/memory_store.py`), kích hoạt tùy chọn qua tham số `decay_policy` của `AdvancedAgent` (mặc định `None` để không ảnh hưởng core).
  - Cơ chế: mỗi fact có độ bền giảm theo hàm mũ `strength = confidence * 0.5 ** (age / effective_half_life)`, trong đó `effective_half_life` tăng thêm theo số lần được nhắc lại (`reinforce_boost`). Fact có `strength < min_strength` bị loại khỏi `User.md`.
  - **Tác động lên recall & rủi ro (`test_bonus_b2_controlled_memory_decay`):** với `half_life_turns=3.0`, fact `name` được nhắc lại định kỳ tiếp tục tồn tại và recall đúng, còn `favorite_food` không được nhắc lại qua 6 lượt bị decay xóa khỏi `User.md` và không còn recall được. Rủi ro thực tế: nếu đặt `half_life` quá ngắn, hệ thống có thể **quên mất các fact ổn định vẫn còn đúng** (như tên, sở thích, dị ứng) chỉ vì người dùng không nhắc lại thường xuyên; thực tế nên áp dụng decay nhẹ hoặc tách nhóm fact bất biến (identity) khỏi fact tạm thời.
- **B3 — Live mode với OpenRouter (+4đ):**
  - Triển khai `_maybe_build_langchain_agent` (dùng `build_chat_model(self.config.model)` từ `lab/src/model_provider.py`, import lazy nên core offline không cần SDK live) và `_reply_live` trong cả `BaselineAgent` và `AdvancedAgent`, lấy `input_tokens` thực từ `input_tokens_from_usage` (fallback về `estimate_tokens`).
  - Bổ sung cờ `python lab/src/benchmark.py --live-demo` để chạy đối chứng Offline vs Live trên cùng kịch bản đính chính/nhiễu (tự ẩn API key với `api_key=REDACTED`).
  - Log chạy thật với OpenRouter (`openai/gpt-4o-mini`, đã loại sạch secret) lưu tại [bonus-live-openrouter.txt](../../lab/results/bonus-live-openrouter.txt):

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (offline) | 170 | 200 | 0.00 | 1.50 | 0 | 0 |
| Advanced (offline) | 165 | 425 | 0.50 | 3.25 | 287 | 0 |
| Baseline (live) | 215 | 609 | 0.00 | 1.75 | 0 | 0 |
| Advanced (live) | 202 | 1007 | 1.00 | 5.00 | 287 | 0 |

  - **So sánh Offline vs Live, chi phí & rủi ro:**
    - *Phát hiện đáng chú ý từ số liệu thật:* cả `Advanced (offline)` và `Advanced (live)` đều tạo ra cùng một `User.md` (`287 bytes`), trong đó cụm `"thích uống cà phê sữa đá"` nằm ở mục `Mối quan tâm kỹ thuật` thay vì `Đồ uống yêu thích`. Ở chế độ offline, agent tra cứu cứng theo field nên bỏ lỡ câu hỏi về đồ uống (`recall = 0.50`); còn ở chế độ live, LLM (`openai/gpt-4o-mini`) đọc toàn bộ `User.md` và hiểu ngữ nghĩa để trả lời chính xác (`recall = 1.00`, `quality = 5.00`).
    - *Đánh đổi chi phí & rủi ro:* Offline xác định 100%, miễn phí, chạy dưới 1 giây, phù hợp kiểm thử hồi quy; còn Live tiêu tốn nhiều prompt tokens hơn (`1007` input tokens thật từ provider so với `425` ước lượng offline do kèm system prompt và tokenizer thực), phát sinh chi phí API, có độ trễ mạng/rate-limit và câu trả lời có thể dao động giữa các lần gọi. Không gửi dữ liệu cá nhân thật và không commit `.env`/API key lên Git.

### 2. Tự đánh giá theo rubric (`docs/RUBRIC.md`)

| Tiêu chí | Nội dung | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator dùng chung, ổn định | 5/5 | `estimate_tokens` xác định, dùng chung hai agent |
| C2 | CRUD hồ sơ & bảo vệ đường dẫn | 10/10 | Đọc/ghi/edit 1 lần, tách user, chặn path traversal |
| C3 | Compact memory có tác dụng | 15/15 | Giữ recent, kế thừa `[Fact]` cũ, giảm 61.7% prompt ở Stress |
| C4 | Baseline & token counters | 10/10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| C5 | Persistent recall qua restart | 15/15 | Đọc trực tiếp từ `User.md`, prompt tính đủ profile+summary+recent |
| C6 | Correction, nhiễu, tách user | 10/10 | Ghi đè fact cũ, lọc câu hỏi/đi họp/câu đùa, pass cả test ngoài dataset |
| C7 | Định nghĩa 6 chỉ số | 10/10 | Đủ 6 cột, chuẩn hóa NFC/casefold, ghi rõ công thức quality và giới hạn |
| C8 | Giao thức benchmark | 10/10 | Recall ngay sau từng conv bằng thread mới riêng, state tạm sạch, lặp lại 100% |
| C9 | Test cá nhân | 5/5 | 4 test cốt lõi + 3 test ngoài dataset + 3 test bonus có assertion chặt |
| C10 | Báo cáo và bằng chứng | 10/10 | Đầy đủ phân tích, log thật, đúng quy cách nộp bài |
| **Tổng bắt buộc** | | **100/100** | |
| B1 | Confidence threshold có tác dụng | +3/3 | Chặn câu phỏng đoán ở `0.7`, cho qua ở `0.3`, có test đối chứng |
| B2 | Memory decay có kiểm soát | +3/3 | Decay xác định theo lượt & reinforcement, nêu rõ rủi ro quên fact đúng |
| B3 | Live mode (OpenRouter) | +4/4 | Dùng `model_provider.py` lazy import, đối chứng offline/live, log đã bỏ secret |
| **Tổng Bonus** | | **+10/10** | Ghi riêng, không thay thế phần bắt buộc |

- **Hạn chế còn lại:** bộ trích xuất fact dựa trên rule/regex tiếng Việt nên có thể bỏ sót hoặc nhận diện chưa tối ưu các cách diễn đạt ẩn ý, câu ghép phức tạp hoặc từ đồng nghĩa nằm ngoài mẫu đã xây dựng; chưa có phép đo với LLM thật.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ:** có sử dụng trợ lý AI (Gemini trong IDE) để đối chiếu yêu cầu của `docs/contracts.md`, gợi ý cấu trúc triển khai CP1–CP5, phân tích các trường hợp đính chính/nhiễu tiếng Việt và rà soát lỗi biên khi chạy test.
- **Tự kiểm chứng:** toàn bộ mã nguồn được đọc hiểu và kiểm tra độc lập bằng `check_frozen.py` (`39/39`), bộ autograder cố định (`27/27`), 7 test cá nhân có ca ngoài dataset (`7/7`), chạy lặp lại `benchmark.py` hai lần để xác nhận tính lặp lại và tự xuất log kết quả thật vào `lab/results/`.
- **Nguồn tham khảo:** tài liệu hướng dẫn và hợp đồng trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`), tài liệu chuẩn Python (`pathlib`, `re`, `unicodedata`, `tempfile`, `dataclasses`), `pytest`, `tabulate`.
- **Khó khăn gặp phải:** cân bằng giữa việc trích xuất đủ fact tiếng Việt tự nhiên (không hardcode theo dataset) và tránh lưu nhầm câu hỏi hoặc thông tin nhiễu; cùng với việc bảo đảm bản tóm tắt sau nhiều lần nén vừa đủ gọn để giảm prompt load rõ rệt ở Stress test vừa không làm rơi các fact quan trọng xuất hiện từ đầu hội thoại.
