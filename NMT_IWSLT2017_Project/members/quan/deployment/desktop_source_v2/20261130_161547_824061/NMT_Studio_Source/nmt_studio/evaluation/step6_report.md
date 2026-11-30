# Báo cáo Bước 6

Điểm chung sử dụng prediction đã lưu, không phải inference đồng nhất. Các hàng PROVISIONAL cần kiểm tra căn chỉnh. Không kết luận nhân quả từ khác biệt kiến trúc, decoding và số tham số.

## Q1
Chênh lệch BLEU theo độ dài (Attention − LSTM):
model          Bahdanau       LSTM  Transformer  attention_minus_lstm
length_group                                                         
1-10          19.588242  16.092262    24.002516              3.495980
11-20         15.993380  10.779505    20.816402              5.213875
21-30         15.446873   8.529843    20.010622              6.917030
>30           12.824228   5.282927    17.555810              7.541301

## Q2
Loss theo quy mô dữ liệu chỉ là bằng chứng mô tả; chưa xác minh cùng subset, nhiều seed hoặc BLEU Test 3K/20K. Không khẳng định Transformer luôn tốt hơn.
               model   train    val  epochs      loss     seconds
0               LSTM   20000  888.0     2.0  5.596022  189.323000
1  Transformer Small    3000  500.0     3.0  6.101300   10.700000
2        Transformer    3000  500.0     3.0  5.990400   25.900000
3  Transformer Small   20000  888.0     2.0  5.289800   43.200000
4        Transformer   20000  888.0     2.0  4.996900  101.200000
5           Bahdanau    3000    NaN     3.0  6.266882   66.821821
6           Bahdanau   20000    NaN     2.0  5.305658  259.558644
7               LSTM  206112  888.0     NaN  3.641722         NaN
8           Bahdanau  206112  888.0     NaN  2.856752         NaN
9        Transformer  206112  888.0     NaN  2.261970         NaN

## Hạn chế
Mẫu 617 giữ nguyên; cần kiểm tra nguyên nhân từ checkpoint. Chưa benchmark decoding chung hoặc đánh giá lỗi ngữ nghĩa thủ công.

## Trạng thái căn chỉnh
      model  rows  raw_reference_matches  encoded_reference_matches  source_matches  unverified_rows  empty  unk_sentences  unk_tokens      alignment
       LSTM  8079                   4199                       8079               0                0      0           4023       10687 TEXT_MATCH_ALL
   Bahdanau  8079                   4199                       8079            6102                0      0           3964        8928 TEXT_MATCH_ALL
Transformer  8079                   8079                       4199            8079                0      1           4421        8660 TEXT_MATCH_ALL

## Lỗi/cảnh báo phần bổ sung
Không ghi nhận.
