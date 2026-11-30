# Bước 6 – Đánh giá Test: Seq2Seq LSTM + Bahdanau Attention (Khải)

- Thời điểm đánh giá: 2026-11-16T16:55:01
- Checkpoint: `/content/drive/MyDrive/NMT_IWSLT2017_Project/members/khai/original/B5/checkpoints/lstm_attention_khai_official_rerun_20261114/best.pt`
- Epoch checkpoint: 14
- Best Validation Loss: 2.856751651906
- Số tham số: 55,045,940
- Chế độ: `eval()` + `inference_mode()`, greedy decoding, không teacher forcing.
- Không huấn luyện/fine-tune và không điều chỉnh checkpoint theo Test.

## Cấu hình mô hình

```json
{
  "embedding_dim": 256,
  "hidden_dim": 512,
  "num_layers": 2,
  "dropout": 0.3,
  "attention": "Bahdanau",
  "pad_id": 0
}
```

## Kết quả định lượng

- Test records: **8,079/8,079**
- Corpus BLEU (SacreBLEU): **21.6738**
- SacreBLEU version: `2.6.0`
- BLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- Empty predictions: 0 (0.0000%)
- Total prediction tokens: 141,139
- Mean prediction length: 17.470 tokens
- Prediction UNK tokens: 8,928
- Sentences with prediction UNK: 3,964 (49.0655%)
- Prediction UNK / total prediction tokens: 6.3257%
- Source OOV mapped to UNK: 2,741 tokens in 1,973 sentences (1.7550% of source tokens)
- Reference OOV mapped to UNK: 6,736 tokens in 3,880 sentences (4.5166% of reference tokens)
- Sentences reaching max decode steps (256): 0
- Inference device: cuda; GPU: Tesla T4
- Total inference time: 30.45 seconds
- Throughput: 265.306 sentences/second

## Quy ước xử lý token

- Source và reference được giải mã từ `test_encoded.jsonl` bằng vocabulary Bước 3.
- Moses detokenization được áp dụng trước khi tính BLEU với tokenizer `13a`.
- `<unk>` trong prediction được giữ lại; UNK từ source/reference được thống kê riêng, không đánh đồng với UNK do mô hình sinh.
- Câu dự đoán rỗng được giữ nguyên và thống kê; không tạo bản dịch thay thế.
- `reached_max_len=True` khi không sinh EOS trong 256 bước.

## Kiểm tra chéo Bước 5

- Best checkpoint metadata khớp epoch 14, Validation Loss và 55.045.940 tham số.
- `history.csv` có 19 epoch liên tục; minimum Validation Loss ở epoch 14 khớp metadata checkpoint.
- B5 `summary.json` có lỗi định dạng JSON đã được ghi nhận trong Audit; file gốc được giữ nguyên và không dùng làm nguồn chính.

## Kiểm tra định tính

- Đã tạo `lstm_attention_khai_test_examples_for_review.csv` gồm tối đa 20 ví dụ cần xem xét thủ công (ưu tiên câu rỗng/UNK/chạm giới hạn, sau đó lấy mẫu có seed 42).
- Các ví dụ chưa được tự động gán nhãn dịch đúng/sai; cần đọc source/reference/prediction để nhận xét nội dung.

## Hạn chế và diễn giải

- BLEU là chỉ số corpus-level; không thay thế đánh giá chất lượng ngữ nghĩa từng câu.
- Greedy decoding chỉ chọn token có xác suất cao nhất từng bước, không tìm kiếm beam.
- Kết quả Test chỉ dùng để báo cáo đánh giá cuối cùng; không quay lại điều chỉnh mô hình dựa trên Test.
