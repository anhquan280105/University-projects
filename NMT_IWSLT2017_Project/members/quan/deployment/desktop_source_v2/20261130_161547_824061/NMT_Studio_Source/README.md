# NMT Studio v2 — English → German

Ứng dụng PySide6 chạy cục bộ trên Windows 10/11 64-bit. Ba mô hình chính thức của nhóm: Seq2Seq LSTM (Nhung), Bahdanau (Khải), Transformer Main (Đạt). Không có API dịch từ bên ngoài, không cần huấn luyện lại.

## Trạng thái bàn giao

Đây là mã nguồn ứng dụng và notebook xuất trọng số, **chưa phải EXE đã được biên dịch trên Windows**. Checkpoint và mã nguồn kiến trúc gốc vẫn nằm trên Drive của nhóm. Notebook xuất model bundle kiểm tra hash, vocabulary, số tham số, strict load, và đối chiếu 24 bản dịch thực tế từ Step7. Chỉ đóng gói nếu tất cả khớp. Kết quả dashboard là dữ liệu đã lưu ở Step6 và Step7, không phải kết quả mới đo trên máy của bạn.

## Bước 1 — Xuất model bundle trên Google Colab

1. Mở `Step7_Export_Desktop_Model_Bundle.ipynb` bằng Colab. Dùng CPU, chỉnh `ROOT` nếu đường dẫn Drive khác.
2. Chạy Runtime → Run all. `ALLOW_TRUSTED_LEGACY_CHECKPOINT=True` chỉ dùng cho checkpoint Nhung đã đối chiếu hash với bản do nhóm tạo; nếu không tin cậy, đặt False (có thể khiến xuất dừng). Không bật chế độ này cho checkpoint ngoài nhóm.
3. Kết quả phải có `PASS 24/24`. Notebook sẽ lưu ZIP và `export_acceptance.json` tại `members/quan/deployment/<timestamp>/` trên Drive. Tải `NMT_Studio_Model_Bundle.zip` về máy. Có thể bật `AUTO_DOWNLOAD=True`, nhưng tải trực tiếp từ Drive thường thuận tiện hơn với file lớn.
4. Giải nén ZIP này vào thư mục mã nguồn. Cấu trúc phải là `NMT_Studio_Source/model_bundle/manifest.json`, không được lồng thêm một cấp `model_bundle/model_bundle`. Không cần gửi lại trọng số cho ChatGPT. Dung lượng trọng số dự kiến khoảng 622 MB, cộng buffers và metadata.

## Bước 2 — Cài đặt và mở ứng dụng

1. Giải nén `NMT_Studio_Source.zip` ra một thư mục có quyền ghi (không chạy trực tiếp trong ZIP).
2. Cài Python 3.12 trở lên, 64-bit từ https://www.python.org/downloads/ (bật Python launcher; kiểm tra `py -3 --version` trong Command Prompt).
3. Bấm đúp `Setup_Windows.bat`. Lần này cần Internet để tải PyTorch CPU, PySide6 và sacremoses. Không cài CUDA mặc định.
4. Bấm đúp `Launch_NMT_Studio.bat`. Trong Settings, chọn thư mục model_bundle nếu không được tự nhận diện. Save settings. Chọn CPU, 1 thread, 60 bước, rồi Translate.
5. Sau lần cài đặt và tải bundle thành công, tắt Internet vẫn dịch được. Không cần mở Colab/Drive, không cần máy chủ. Giữ nguyên thư mục mã nguồn và `.venv`.

## Bước 3 — Kiểm thử tại máy đích

- Translation: `Good morning!` — thử lần lượt cả ba model, kỳ vọng `Guten Morgen!` (theo lần nghiệm thu Colab).
- Compare Models: nhập câu dài, chọn cả ba mô hình; kiểm tra 3 kết quả và độ trễ.
- Decoding Analysis: chọn Transformer, `Sort of.` — theo nghiệm thu, bước đầu chọn EOS; app cần hiển thị bản dịch rỗng và EOS (không tự sửa). Kết quả có thể khác nếu phiên bản PyTorch/CPU thay đổi.
- Evaluation: kiểm tra BLEU 8.6780 / 14.9837 / 19.6452 và benchmark CPU đã lưu.
- History: kiểm tra lưu, xuất CSV; xóa lịch sử nếu muốn. Lịch sử lưu cục bộ ở `%LOCALAPPDATA%\NMT_Studio\history.sqlite3`.
- Thử đóng Internet và mở lại ứng dụng. Nếu có lỗi, chụp thông báo lỗi và gửi `export_acceptance.json` (không cần checkpoint).

Có thể chạy kiểm tra tự động sau khi setup: `.venv\Scripts\python.exe verify_local.py`. Lệnh này thực hiện 24 bản dịch thật rồi so sánh token và nội dung với lần nghiệm thu Colab. Nếu lệch, báo FAIL thay vì giả lập kết quả. Nó không yêu cầu mở GUI.

## Bước 4 — Đóng gói EXE (Windows)

Sau khi kiểm thử mã nguồn thành công, bấm `Build_EXE_Windows.bat` (lần đầu cần Internet để cài PyInstaller). File đích dự kiến: `dist\NMT_Studio\NMT_Studio.exe`. **Giữ nguyên toàn bộ thư mục `dist\NMT_Studio`**, bao gồm `_internal` và `model_bundle`, khi chuyển máy. Đây là dạng portable/onedir, không phải một EXE chứa tất cả. Có thể tạo shortcut tới EXE. Không sao chép một mình EXE ra ngoài thư mục. Thử trên Windows đích và offline trước khi nộp. Một số phần mềm bảo mật có thể yêu cầu xác minh file chưa ký. Chưa có bộ cài Setup.exe.

## Các màn hình

Translation, Compare Models, Evaluation, Decoding Analysis, History, Settings, About Project.

Inference dùng FP32, greedy, Moses tokenizer/detokenizer và vocabulary chung. Giới hạn nguồn 255 token + EOS; đầu ra mặc định 60 bước, chỉnh 1–255. Chỉ giữ một model trong RAM/VRAM tại một thời điểm; khi chuyển model phải nạp lại. Latency hiển thị chỉ đo decoding (bao gồm encode của mạng và kiểm tra logits), không bao gồm đọc checkpoint, tokenization hay render UI; trace thêm chi phí tính xác suất. CUDA chỉ khả dụng nếu tự cài phiên bản PyTorch tương thích CUDA, không nằm trong bản setup CPU mặc định.

## Lưu ý dữ liệu và bảo mật

- Không ghi đè checkpoint, vocabulary hay kết quả cũ. Export tạo thư mục timestamp mới. Model bundle chỉ gồm trọng số, mã Python trong src và vocab; không bao gồm corpus Train/Test hoặc toàn bộ dự án.
- App chỉ đọc model bundle đáng tin cậy. `weights_only=True` khi chạy Desktop, kiểm tra checksum theo manifest và hash mã kiến trúc/vocab đã nghiệm thu. Các module Python của bundle là mã thực thi, không mở bundle không rõ nguồn.
- BLEU/chrF là corpus metric trên 8.079 mẫu, không phải điểm chất lượng của câu nhập hiện tại. Các protocol B6/B7 khác nhau; không suy diễn tốc độ GPU từ benchmark CPU. Dịch có thể sai từ, tên riêng, lặp, UNK hoặc EOS sớm.
- Giao diện không gửi dữ liệu lên Internet; lịch sử SQLite có thể chứa văn bản riêng tư ở dạng đọc được trên máy. Bỏ chọn lưu lịch sử trong Settings nếu cần.
- Khi lỗi phiên bản/runtime, ghi lại lỗi cụ thể, `python --version`, `torch.__version__` và kết quả `verify_local.py`. Cần thử thật trên Windows; chưa xác nhận tương thích PyInstaller với mọi phiên bản torch.

## Nâng cấp v1 → v2

- Đóng ứng dụng trước khi cập nhật. Sao lưu mã nguồn cũ, không xóa `.venv`, `model_bundle` hoặc thư mục lịch sử trong `%LOCALAPPDATA%\NMT_Studio`.
- Giải nén ZIP v2 và chép đè các tệp mã nguồn vào thư mục v1 (cùng cấp `run_app.py`); giữ nguyên model bundle và môi trường hiện có.
- Chạy `Launch_NMT_Studio.bat`, nếu môi trường cũ chạy tốt thì không cần setup lại. Chọn Settings → Appearance để đổi Light/Dark.
- Kiểm tra lại `verify_local.py` và 7 màn hình; kiểm tra màu bảng, UNK, biểu đồ trực tiếp, History và offline. Chỉ build EXE sau khi đạt.
- Python 3.12+ được kiểm tra khi setup; các thư viện vẫn phải có wheel tương thích phiên bản cụ thể.
- v2 không sửa `engine.py`, cấu hình mô hình hay dữ liệu thực nghiệm. Lịch sử SQLite và định danh QSettings vẫn dùng như v1. Cột OOV đầu vào và UNK đầu ra là hai chỉ số riêng biệt.
- Tính tương thích Windows, GUI, đóng gói EXE cần kiểm tra thực tế; các biểu đồ live dùng thời gian suy luận của lần chạy hiện tại, không gồm thời gian nạp model.
