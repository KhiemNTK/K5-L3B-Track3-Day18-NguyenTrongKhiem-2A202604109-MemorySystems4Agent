# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Trọng Khiêm
- MSSV: 2A202604109
- [Repository cá nhân](https://github.com/KhiemNTK/K5-L3B-Track3-Day18-NguyenTrongKhiem-2A202604109-MemorySystems4Agent)
- Phiên bản đã đo là commit nền `8d8faec2a61bdfc5b9eb48ce16a0cd78c2b83910` cộng working-tree patch `05787516115b64ad106915d1aae5291cc0864a4f` cho `lab/src` và `lab/tests/student/test_agents.py`. Lấy lại patch bằng `git diff HEAD -- lab/src lab/tests/student/test_agents.py | git patch-id --stable`. Khi commit phiên bản cuối, cập nhật mốc này bằng commit hash đã nộp.
- Lần đo ngày 02/12/2026 dùng Windows, Python 3.12.10, pytest 9.2.0, python-dotenv 1.2.4 và tabulate 0.10.0 đã có trên máy. Tùy chọn `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` giới hạn pytest ở các plugin cần cho bài lab.

Chuẩn bị môi trường theo [README](../../README.md) và cài bộ offline bằng `python -m pip install -r lab/config/requirements.txt`. Các lệnh kiểm chứng chạy từ thư mục gốc repo.

```powershell
$env:LAB_FORCE_OFFLINE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -X utf8 -B lab/tools/check_frozen.py
python -X utf8 -B lab/tools/test_lab.py lab/tests/autograder -q
python -X utf8 -B lab/tools/test_lab.py lab/tests/student -q
python -X utf8 -B lab/tools/test_lab.py -q
python -X utf8 -B lab/src/benchmark.py
python -X utf8 -B lab/src/benchmark.py
```

## Thiết kế CP1–CP3

1. **Lịch sử trong phiên.** Baseline giữ toàn bộ message và fact đã trích trong RAM theo cặp user/thread. Mỗi lượt chỉ trích fact từ message mới. Thread mới bắt đầu với state rỗng. Advanced giữ nguyên văn các message gần nhất để phục vụ lượt hỏi tiếp. [BaselineAgent](../../lab/src/agent_baseline.py)
2. **Hồ sơ bền vững.** Advanced lưu fact thành các dòng Markdown có nhãn trong `User.md`. Đường dẫn dùng SHA-256 của user ID và kiểm tra thư mục sau khi resolve để chặn ghi ngoài thư mục hồ sơ. Mỗi field chỉ có một giá trị hiện tại. Sau khi agent được tạo lại, nó đọc file cũ để trả lời trong thread mới. [UserProfileStore](../../lab/src/memory_store.py), [AdvancedAgent](../../lab/src/agent_advanced.py)
3. **Nén lịch sử theo thread.** Khi context vượt ngưỡng và có message cũ để nén, manager giữ recent messages, hợp nhất fact với summary cũ và chọn tối đa sáu ghi chú. Ngưỡng mặc định là 600 token ước lượng với bốn message gần nhất được giữ khi compact. Message đơn lẻ dài có thể làm context vượt ngưỡng. Summary và bộ đếm tách theo user/thread. [CompactMemoryManager](../../lab/src/memory_store.py)

Cả hai agent dùng `ceil(len(text.strip()) / 4)` để ước lượng token, kể cả trường hợp chuỗi rỗng trả 0. Advanced trích fact, cập nhật hồ sơ, thêm lượt user, đo prompt có hồ sơ, summary và recent messages, rồi tạo câu trả lời và cộng counter. Trong cùng một field, fact mới thay giá trị cũ. Các dấu hiệu câu hỏi, chuyến đi họp, câu đùa, phủ định hoặc dự định giúp lọc thông tin trước khi ghi.

## Hai bảng benchmark CP4

Hai lần chạy từ state tạm sạch cho output giống nhau. Standard gồm 10 conversation, 101 lượt học và 14 câu recall. Stress gồm 1 conversation, 16 lượt học và 3 câu recall. [Log benchmark](../../lab/results/benchmark.txt)

### Standard benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3186 | 15726 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 3111 | 24142 | 0.93 | 4.64 | 586 | 0 |

### Long-context stress benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2728 | 22466 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2732 | 9458 | 1.00 | 5.00 | 284 | 17 |

Hai agent nhận cùng thứ tự hội thoại. Ngay sau mỗi hội thoại, runner hỏi từng câu recall trên một thread riêng. Hồ sơ còn hiệu lực trong cùng suite. Mỗi cặp agent và suite có một thư mục tạm riêng. Danh sách đáp án chỉ được dùng trong scorer. [Benchmark runner](../../lab/src/benchmark.py)

- **Recall** lấy trung bình điểm theo câu. So khớp chuỗi con sau khi chuẩn hóa NFC và `casefold()`. Mỗi câu đạt 1 nếu khớp hết, 0.5 nếu khớp một phần và 0 nếu không khớp hoặc kỳ vọng rỗng.
- **Quality** lấy trung bình `5 × số chuỗi kỳ vọng khớp / tổng số chuỗi kỳ vọng` theo câu. Kỳ vọng rỗng nhận 0.
- **Agent tokens only** cộng user và assistant một lần cho mỗi lượt. **Prompt tokens processed** cộng toàn bộ context ước lượng ở từng lượt, gồm lượt user hiện tại một lần. **Compactions** cộng các lần compact trên cả training thread và recall thread. **Memory growth** lấy tổng byte file hồ sơ cuối suite trừ tổng byte đầu suite cho mọi user.

## Phân tích và test CP5

Ở Standard, Advanced xử lý thêm 8.416 prompt token ước lượng, tăng khoảng 53,5% so với Baseline. Hồ sơ được đưa vào context ở mỗi lượt và không có compaction. Phần chi phí này đi cùng khả năng recall qua thread mới. Hai câu được tính điểm một phần do preference được trả lại với cụm “bullet ngắn”, còn chuỗi kỳ vọng là “ngắn gọn”.

Ở Stress, Advanced compact 17 lần và giảm 13.008 prompt token ước lượng, tương đương 57,9% so với Baseline. Cả hai agent sinh lượng token user/assistant gần nhau. Chênh lệch prompt chủ yếu đến từ số lần context dài được xử lý lại. Recall đạt 1.00 trên ba câu hỏi về hồ sơ, kể cả khi câu hỏi nhắc đến nơi ở hoặc nghề cũ.

Mức tăng hồ sơ 586 byte và 284 byte đo kích thước file trên đĩa của hai suite, gồm cả metadata B2. RAM cho summary và recent messages nằm ngoài chỉ số này. Summary giữ các fact và ghi chú ưu tiên nên có thể bỏ chi tiết ít xuất hiện. Scorer có thể cho điểm khi response chứa cả fact mới lẫn fact cũ, vì vậy test correction kiểm tra sự vắng mặt của fact cũ trong cả response và file. Điểm quality đo mức bao phủ chuỗi. Số token là ước lượng của chương trình offline, phục vụ so sánh context giữa hai agent.

| Test cá nhân | Hành vi được kiểm tra |
|---|---|
| `test_user_markdown_read_write_edit` | Đọc hồ sơ mới, ghi dưới root, sửa đúng lần khớp đầu, đo byte UTF-8 và đọc lại qua store mới. |
| `test_compact_trigger` | Compact nhiều lần, giữ đúng hai message cuối, giữ fact cũ, nén ngắn hơn phần lịch sử thay thế và tách thread. |
| `test_cross_session_recall` | Baseline nhớ cùng thread rồi quên qua thread mới. Khi trùng thread ID, mỗi user vẫn có lịch sử riêng. Advanced nhớ sau khi tạo lại instance và tách hồ sơ theo user. |
| `test_compact_reduces_prompt_load_on_long_thread` | Cùng chuỗi 20 lượt, Advanced có compaction và xử lý ít prompt token hơn. Summary vẫn trả lại nội dung về hàng đợi. |
| `test_profile_correction_ignores_questions_and_future_jobs` | Ca ngoài dataset cập nhật nghề và nơi ở, bỏ địa điểm đi họp, dự định, phủ định và câu recall thiếu dấu hỏi. Kiểm tra cả file và response sau khi tạo lại instance. |
| `test_confidence_threshold_keeps_uncertain_fact_from_overwriting_confirmed_fact` | Cùng input và hai ngưỡng cho kết quả lưu/recall khác nhau theo độ chắc chắn. |
| `test_volatile_preferences_expire_and_reconfirmation_refreshes_ttl` | Đồng hồ giả xác nhận hết hạn đúng ngày 30, xóa fact, gia hạn khi xác nhận lại và di trú hồ sơ cũ. |
| `test_live_mode_routes_through_provider_and_reports_usage` | Model giả kiểm tra prompt, usage và rollback; cùng fact được recall offline ở thread mới. |

Lượt chạy ban đầu phát hiện hai lỗi. Baseline trả tên của user khác nếu dùng chung thread ID. Advanced ghi nghề dự định thành nghề hiện tại. Khóa phiên Baseline được mở rộng thành cặp user/thread. Bộ trích xuất kiểm tra từ chỉ ý định và phủ định trước khi ghi fact. Bản kiểm cuối: test cá nhân **8/8**, autograder **27/27**, toàn bộ suite **55/55**, checker **39/39** file khóa. Hai lần benchmark offline cho output giống hệt nhau. [Test cá nhân](../../lab/tests/student/test_agents.py), [log autograder](../../lab/results/pytest-core.txt), [log toàn bộ](../../lab/results/pytest-all.txt), [log benchmark](../../lab/results/benchmark.txt)

## Bonus và tự đánh giá

Mức tự đánh giá dự kiến là **100/100 phần bắt buộc và 10/10 bonus** dựa trên code, test, benchmark, báo cáo và smoke test live có trong repo. Đây là tự đánh giá; điểm chính thức do người chấm quyết định qua code, log và vấn đáp. [Rubric](../../docs/RUBRIC.md)

| Tiêu chí | Điểm rubric | Bằng chứng local |
|---|---:|---|
| C1 | 5 | Estimator dùng chung, xử lý chuỗi rỗng và chuỗi có nội dung. |
| C2 | 10 | CRUD, tách user, kiểm tra đường dẫn dưới profile root. |
| C3 | 15 | Giữ recent và fact cũ qua nhiều lần compact, giảm prompt load ở Stress. |
| C4 | 10 | Baseline nhớ cùng thread, tách user và thread, đo token ở mỗi lượt. |
| C5 | 15 | Advanced tái tạo instance từ cùng state, đo cả profile, summary và recent. |
| C6 | 10 | Correction thắng fact cũ, lọc nhiễu, kiểm tra cả response và hồ sơ. |
| C7 | 10 | Hai bảng đủ sáu chỉ số, công thức recall và quality có giới hạn rõ. |
| C8 | 10 | Test spy kiểm tra giao thức; [hai benchmark trên state sạch](../../lab/results/benchmark.txt) và [lần chạy lặp](../../lab/results/benchmark-repeat.txt) trùng kết quả. |
| C9 | 5 | Bốn test scaffold có assertion và một ca ngoài dataset. |
| C10 | 10 | Báo cáo đúng tên; [core](../../lab/results/pytest-core.txt), [student](../../lab/results/pytest-student.txt), [full suite](../../lab/results/pytest-all.txt), [frozen](../../lab/results/frozen-check.txt) và benchmark logs có kết quả chạy thật. Cần gắn commit khi nộp. |

### B1 — Confidence threshold

Bộ trích xuất gắn điểm xác định cho từng fact theo câu chứa fact. Câu khẳng định thông thường nhận 0.95. Dấu hiệu do dự như “hình như”, “có lẽ”, “chưa chắc”, “không chắc”, “không nhớ rõ” hoặc “nghe nói” nhận 0.45. Advanced chỉ ghi fact nếu điểm lớn hơn hoặc bằng `confidence_threshold`, mặc định 0.7. Ngưỡng ngoài khoảng 0–1 bị từ chối.

Test đối chứng hai state sạch với cùng dữ liệu. Cả hai trước tiên xác nhận đồ uống là trà sen, sau đó nhận câu “Hình như đồ uống yêu thích là cà phê.” Với ngưỡng 0.7, hồ sơ sau khi tạo lại agent vẫn giữ trà sen. Với ngưỡng 0.4, fact cà phê được chấp nhận và thành kết quả recall. Test cá nhân B1 pass cùng nhóm test offline. [Log kiểm tra B1](../../lab/results/bonus-b1.txt)

Quy tắc này giải thích được nhưng không phải xác suất hiệu chuẩn từ model. Một từ do dự trong câu sẽ giảm điểm mọi fact trích từ câu đó. Ngưỡng thấp tăng khả năng ghi nhận nhưng cũng tăng nguy cơ ghi sai fact.

### B2 — Memory decay

Đồ uống và món ăn yêu thích được xem là fact có thể thay đổi. Hồ sơ lưu timestamp UTC ở dòng metadata cho hai field này. Sau 30 ngày từ lần xác nhận, fact cùng timestamp bị xóa khỏi hồ sơ và không được trả lời hoặc đưa vào prompt. Câu recall không gia hạn thời hạn. Xác nhận lại fact tạo timestamp mới. Fact trong hồ sơ cũ chưa có timestamp được đóng dấu một lần khi đọc lần đầu, nên vẫn dùng được và sau đó bắt đầu tính hạn.

Test với đồng hồ giả xác nhận cả hai preference còn dùng được ngày 29, hết hạn chính xác ngày 30, được xóa khỏi file, và đồ uống được xác nhận lại thì còn hiệu lực thêm 29 ngày. Test cũng nạp hồ sơ cũ chưa có metadata rồi kiểm tra chu kỳ hết hạn. [Log kiểm tra B2](../../lab/results/bonus-b2.txt)

TTL cố định giảm độ phức tạp và tái lập được nhưng có thể quên sở thích vẫn còn đúng nếu người dùng lâu ngày không xác nhận. Chỉ hai preference dễ đổi chịu decay. B1 và B2 có đối chứng xác định, đủ bằng chứng local để tự đánh giá **6/10 dự kiến**. B3 được kiểm tra thêm bằng provider thật như dưới đây.

### B3 — Live mode

Advanced khởi tạo provider từ `LabConfig.model` khi `live_mode=True` và không bị ép offline. Luồng live dùng cùng bước extraction, B1 confidence threshold, B2 expiry, hồ sơ và compact history như offline. Prompt gửi gồm chỉ dẫn hệ thống, fact còn hiệu lực, summary và recent messages. Response trả về mode, prompt estimate, token input/output provider báo và latency của lần gọi. Khi provider lỗi hoặc trả response rỗng, lượt user bị rollback khỏi compact history và lỗi được trả lên caller.

Test model giả kiểm tra prompt, routing, usage, ép offline và rollback khi provider lỗi. [Test B3](../../lab/tests/student/test_agents.py) Ngày 02/12/2026, smoke test thật dùng OpenRouter `openai/gpt-4o-mini` với tên giả lập `Lan Anh`: agent lưu hồ sơ trong thread học, rồi recall đúng ở thread mới. Hai request báo tổng 108 input tokens, 28 output tokens và latency 2.815 s / 1.192 s. Cùng chuỗi fact/recall ở offline cũng lưu hồ sơ và recall đúng ở thread mới, với 20 prompt tokens ước lượng. [Log B3 đã bỏ credential](../../lab/results/bonus-b3.txt)

Theo giá niêm yết tại thời điểm ghi log ($0.15/M input, $0.60/M output), hai request ước tính khoảng **$0.000033 USD**, chưa tính phí mua credit hoặc thuế. [Giá model trên OpenRouter](https://openrouter.ai/openai/gpt-4o-mini/providers). Mỗi lượt live có thể gửi lại profile và phần hội thoại liên quan nên chi phí tăng theo prompt; giá, định tuyến và chất lượng có thể đổi theo thời điểm. Smoke test dùng dữ liệu tổng hợp và không ghi key vào log.

## AI, tài liệu tham khảo và khó khăn

**Công cụ AI.** OpenAI Codex hỗ trợ đọc đề, triển khai code, viết test. Việc đối chiếu với file `User.md`, assertion và log benchmark cho phép kiểm chứng từng kết luận bằng lệnh ở đầu báo cáo.

**Điểm cần giải thích khi bảo vệ.** Khi câu hỏi chứa lại fact, bộ trích xuất có thể nhận câu hỏi thành lời khẳng định nếu chỉ dựa vào dấu hỏi. Ca recall thiếu dấu hỏi kiểm tra lỗi này ở cả câu trả lời và hồ sơ. Với compact, phép đo so sánh tổng prompt trên cả chuỗi vì cùng một message cũ có thể được tính lại ở nhiều lượt. Nhận diện fact hiện hỗ trợ các mẫu câu tiếng Việt phổ biến và danh sách địa danh cung cấp sẵn.

**Tài liệu đã dùng.** [Checkpoint](../../docs/CHECKPOINTS.md), [hợp đồng và phép đo](../../docs/contracts.md), [hướng dẫn thực hành](../../docs/student_guide.md) và [yêu cầu nộp bài](../../docs/SUBMISSION.md).
