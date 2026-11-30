# Báo cáo đánh giá — Transformer Main (Đạt)

> Đánh giá độc lập trên tập Test IWSLT 2017 (Anh → Đức). Chưa so sánh, xếp hạng hay kết luận giữa ba mô hình.

## 1. Mục tiêu và dữ liệu đánh giá

- Mục tiêu: đánh giá checkpoint tốt nhất của Transformer Main trên toàn bộ 8.079 cặp câu Test. Không huấn luyện lại, không thay đổi trọng số, không dùng Test để chọn checkpoint hay điều chỉnh tham số.
- Câu nguồn: `data/features/test_encoded.jsonl`, đã qua tiền xử lý Bước 2–3 (chuẩn hóa NFC và khoảng trắng, Moses tokenizer, vocabulary cấp từ, thêm EOS).
- Câu tham chiếu: `data/processed/test.jsonl`, văn bản sau làm sạch, chưa tokenize. Căn hàng processed ↔ tokenized ↔ encoded đã được kiểm tra: khớp 8.079/8.079 câu.

## 2. Checkpoint và cấu hình mô hình

- Checkpoint: `best.pt`, epoch 17, validation loss 2,26197. Nạp bằng `load_state_dict(strict=True)`: 260 state keys, không thiếu, không thừa.
- MD5 của best.pt trước và sau đánh giá: `1f39d3d7932ed799935a462218578f9b` và `1f39d3d7932ed799935a462218578f9b` (giống nhau, checkpoint không bị thay đổi).
- Cấu hình (`configs/transformer.yaml`): d_model 512, 4 attention heads, 6 encoder layers, 6 decoder layers, feed-forward 1024, dropout 0,3, attention dropout 0,1, Pre-LayerNorm, tied output embedding.
- Transformer Main có 62.299.444 tham số học được (xấp xỉ 62,3M). Output embedding được chia sẻ trọng số với embedding tiếng Đức (tied output embedding), vì vậy ma trận trọng số dùng chung chỉ được tính một lần khi đếm số tham số duy nhất.

## 3. Quy trình dịch và tính BLEU

- Giải mã: **greedy decoding**. Độ dài sinh tối đa của mỗi câu là 1,2 × độ dài câu nguồn (tính cả EOS) + 10 token; dừng khi sinh EOS. Độ chính xác số học khi suy luận: fp32.
- Hậu xử lý: bỏ BOS, EOS, PAD; ánh xạ ID sang token; ghép câu bằng `MosesDetokenizer(lang="de")` (đồng thời bỏ escape `&apos;`, `&quot;`, ...).
- Xử lý `<unk>`: Giữ nguyên chuỗi '<unk>' trong prediction khi lưu và khi tính BLEU; không xóa, không thay thế, không loại bỏ câu nào. Tokenizer 13a của SacreBLEU tách '<unk>' thành '<', 'unk', '>' nên không khớp n-gram nào của tham chiếu (luôn bị tính là sai).
- BLEU: corpus-level bằng SacreBLEU với cấu hình mặc định, không lấy trung bình BLEU từng câu. Signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.
- Môi trường: python 3.13.16, torch 2.14.1+cu130, sacrebleu 2.6.0, sacremoses 0.2.0; thiết bị Tesla T4.

## 4. Kết quả định lượng

| Chỉ số | Giá trị |
|---|---|
| Số câu Test dịch thành công | 8.079 / 8.079 |
| **BLEU (corpus)** | **19,65** |
| Precision 1/2/3/4-gram | 50,4 / 25,1 / 14,2 / 8,3 |
| Brevity penalty | 1,000 |
| Tỷ lệ độ dài bản dịch / tham chiếu | 1,126 |
| chrF (bổ sung) | 47,29 |
| Bản dịch rỗng | 1 |
| Câu chạm giới hạn độ dài mà chưa sinh EOS | 6 |
| Câu có dấu hiệu lặp từ/cụm từ | 816 (10,10%) |
| Thời gian dịch toàn bộ Test | 90,0 giây |
| Tốc độ dịch trung bình | 89,8 câu/giây |

**BLEU theo độ dài câu nguồn** (số token Moses, không tính EOS):

| Nhóm độ dài | Số câu | BLEU | Tỷ lệ câu có `<unk>` |
|---|---|---|---|
| 1-10 | 2.134 | 24,00 | 32,9% |
| 11-20 | 3.057 | 20,82 | 51,2% |
| 21-30 | 1.586 | 20,01 | 66,7% |
| >30 | 1.302 | 17,56 | 84,2% |

## 5. Thống kê `<unk>` và phân tích từ hiếm

| Chỉ số | Giá trị |
|---|---|
| Tổng token `<unk>` trong bản dịch | 8.660 |
| Tổng token được sinh (không tính BOS/EOS/PAD) | 150.720 |
| Tỷ lệ token `<unk>` | 5,75% |
| Số câu có ít nhất một `<unk>` | 4.421 / 8.079 (54,72%) |
| Token OOV trong tham chiếu (không có trong vocab_de) | 6.736 / 149.139 (4,52%) |
| Câu tham chiếu có ít nhất một từ OOV | 3.880 |

**Phân biệt OOV và từ hiếm.** *Từ OOV* là từ không tồn tại trong vocabulary. *Từ hiếm* là từ có trong vocab_de và xuất hiện ≤ 10 lần trong tập Train. Bản dịch chứa `<unk>` **không** chứng minh từ tương ứng là OOV. Ví dụ đã xác minh: *Forschungsprojekt* có trong vocab_de (ID 20106) nhưng chỉ xuất hiện 7 lần trong tập Train; việc mô hình dự đoán `<unk>` thay cho từ này là do mô hình chưa học tốt một từ hiếm, không phải do OOV.

Với mỗi câu dịch có `<unk>`, các từ của câu tham chiếu không xuất hiện trong bản dịch được coi là **ứng viên** cho vị trí `<unk>`. Đây là phép đối chiếu gần đúng, không khẳng định chắc chắn `<unk>` thay cho từ nào.

| Nhóm câu có `<unk>` (theo ứng viên) | Số câu |
|---|---|
| Có ít nhất một ứng viên OOV | 3.210 |
| Không có OOV, có ứng viên là từ hiếm trong vocab | 581 |
| Không có ứng viên OOV hay từ hiếm | 630 |

Các ứng viên OOV / từ hiếm gặp nhiều nhất trong các câu có `<unk>`:

| Từ | Loại | ID trong vocab | Tần suất ở Train | Số câu |
|---|---|---|---|---|
| Eifersucht | từ hiếm | 15770 | 10 | 27 |
| Durchhaltevermögen | từ hiếm | 18240 | 8 | 16 |
| 20er | từ hiếm | 16732 | 9 | 13 |
| Proust | OOV | — | 4 | 13 |
| ER | OOV | — | 0 | 13 |
| Widrigkeiten | từ hiếm | 23459 | 6 | 11 |
| Marmelade | OOV | — | 2 | 11 |
| Oz | từ hiếm | 17229 | 9 | 11 |
| Mogadischu | OOV | — | 1 | 11 |
| littleBits | OOV | — | 0 | 10 |
| Nordkoreaner | từ hiếm | 25922 | 5 | 10 |
| Holmes | OOV | — | 2 | 10 |
| Vertrauenswürdigkeit | từ hiếm | 20900 | 7 | 10 |
| Entropica | OOV | — | 0 | 10 |
| Nathaniel | từ hiếm | 20519 | 7 | 9 |

**Ví dụ câu có `<unk>`:**

- **#285**  
  EN: It's not about our ridiculous passion for hormones, our insistence on having bigger food, better food, singular food.  
  REF: Es geht nicht um unsere lächerliche Leidenschaft für Hormone, unser Beharren auf größerer Nahrung, besserer Nahrung, einzigartiger Nahrung.  
  HYP: Es geht nicht um unsere `<unk>` Leidenschaft für Hormone, unsere `<unk>`, größere Nahrung, besseres Essen, nur nur Nahrung.  
  Ứng viên: Beharren (OOV); einzigartiger (ID 17658, 9 lần ở Train)
- **#1244**  
  EN: The world today has 6.8 billion people.  
  REF: Heute leben 6,8 Milliarden Menschen,  
  HYP: Die Welt heute hat `<unk>` Milliarden Menschen.  
  Ứng viên: 6,8 (OOV)
- **#1611**  
  EN: It's really like an Easy Street for bacteria, with the occasional interruption of the unintended forced rush to the exit.  
  REF: Es ist wirklich ein leichter weg für Bakterien, mit gelegentlichen Unterbrechungen der unbeabsichtigten, jeodch gezwungen Stoß zum Ausgang.  
  HYP: Es ist wirklich wie eine einfache Street für Bakterien, mit den gelegentlich `<unk>` `<unk>` des `<unk>` gezwungen, zum `<unk>` zu werden.  
  Ứng viên: gelegentlichen (ID 27323, 5 lần ở Train); unbeabsichtigten (ID 24374, 6 lần ở Train); jeodch (OOV); Stoß (ID 16146, 10 lần ở Train)
- **#2549**  
  EN: And so the film explores this whole idea -- It's what? In perpetuity, forever?  
  REF: Und so wird der Film diese ganze Idee untersuchen -- Das ist was? In Ewigkeit, für immer?  
  HYP: Und so sieht der Film diese ganze Idee aus – es ist was? In `<unk>`, ewig?  
  Ứng viên: không có ứng viên OOV hay từ hiếm
- **#2818**  
  EN: I'm going to go to one of my favorite parts in this painting, and I'm really going to get to the cracks.  
  REF: Ich werde in einen meiner Lieblingsteile dieses Bildes zoomen, bis ich wirklich bei den Rissen bin.  
  HYP: Ich werde in einem meiner `<unk>` in diesem Gemälde gehen und ich werde wirklich in die Risse kommen.  
  Ứng viên: Lieblingsteile (OOV); Rissen (OOV)
- **#3174**  
  EN: Because tastemakers like Jimmy Kimmel introduce us to new and interesting things and bring them to a larger audience.  
  REF: Denn Tastemaker wie Jimmy Kimmel stellen uns neue und interessante Dinge vor und zeigen sie einem großen Publikum.  
  HYP: Weil `<unk>` wie Jimmy `<unk>` uns neue und interessante Dinge vorstellen und sie zu einem größeren Publikum bringen.  
  Ứng viên: Tastemaker (OOV); Kimmel (OOV)
- **#6938**  
  EN: You only need 1,000 to understand the basic literacy.  
  REF: Sie brauchen nur 1.000 Schriftzeichen für ein einfaches Schriftverständnis.  
  HYP: Man braucht nur 1000, um die grundlegenden `<unk>` zu verstehen.  
  Ứng viên: Schriftverständnis (OOV)
- **#8053**  
  EN: This behavior is remarkable in part because we never gave Entropica a goal.  
  REF: Dieses Verhalten ist bemerkenswert, weil wir Entropia nie ein Ziel gegeben haben.  
  HYP: Dieses Verhalten ist bemerkenswert, weil wir nie ein Ziel `<unk>` haben.  
  Ứng viên: Entropia (OOV)

## 6. Ví dụ bản dịch

Ví dụ được chọn theo sentence-BLEU **chỉ để minh họa** (câu nguồn 8–25 token). Điểm đánh giá chính thức là corpus BLEU ở mục 4.

**Bản dịch tốt:**

- **#2790** (sentence-BLEU 100,0)  
  EN: If the museum has given us the image, you click on it.  
  REF: Wenn das Museum uns das Bild gegeben hat, klicken Sie darauf.  
  HYP: Wenn das Museum uns das Bild gegeben hat, klicken Sie darauf.
- **#3587** (sentence-BLEU 100,0)  
  EN: We're more than that, we're citizens.  
  REF: Wir sind mehr als das, wir sind Bürger.  
  HYP: Wir sind mehr als das, wir sind Bürger.
- **#7724** (sentence-BLEU 100,0)  
  EN: Every day, I am so grateful because I am a woman.  
  REF: Jeden Tag bin ich so dankbar, weil ich eine Frau bin.  
  HYP: Jeden Tag bin ich so dankbar, weil ich eine Frau bin.
- **#1364** (sentence-BLEU 100,0)  
  EN: So, what do we have to do?  
  REF: Was müssen wir also tun?  
  HYP: Was müssen wir also tun?
- **#4878** (sentence-BLEU 100,0)  
  EN: He wasn't alone when he started.  
  REF: Er war nicht allein, als er begann.  
  HYP: Er war nicht allein, als er begann.

**Bản dịch chưa tốt:**

- **#6329** (sentence-BLEU 0,0)  
  EN: In your living room, in full imaginative broadband, picture Britney Spears.  
  REF: Hier stell dir mit der ganzen Leistung deiner Vorstellungskraft Britney Spears vor.  
  HYP: In Ihrem Wohnzimmer, in voller `<unk>`, Bild, das ist es,
- **#1298** (sentence-BLEU 0,5)  
  EN: People need to feel good about it.  
  REF: Die Menschen müssen sich dabei gut fühlen. 184 00:10:20,000 --&gt; 00:10:25,000 Also drei sehr schwierige Probleme, die vielleicht lösbar sind  
  HYP: Die Leute müssen gut darüber fühlen.
- **#6175** (sentence-BLEU 1,1)  
  EN: Finally, my senior year, ASU decided to do a show called "They Dance Real Slow in Jackson."  
  REF: In meinem Abschlussjahr plante die ASU schließlich ein Stück mit dem Titel "Sie tanzen in Jackson echt langsam".  
  HYP: Schließlich entschied ich mich, eine Show zu machen, die "`<unk>`", die "`<unk>`, `<unk>`, die" `<unk>`, `<unk>`, die "`<unk>`,"
- **#6324** (sentence-BLEU 1,6)  
  EN: Cookie Monster is waving at you from his perch on top of a tan horse.  
  REF: Es winkt dir vom Rücken eines gelb-braunen Pferdes aus zu.  
  HYP: Das `<unk>` ist, dass Sie von seinem `<unk>` oben auf einem `<unk>` Pferd `<unk>`.
- **#7162** (sentence-BLEU 1,6)  
  EN: Aspiring to the chiseled jaw lines and ripped six packs of superhero-like sports stars and playboy music artists.  
  REF: Das Streben nach dem kantigem Gesicht und dem Waschbrettbauch der heldenhaften Sportler und Playboy-Musikstars.  
  HYP: `<unk>` bis zum `<unk>` und `<unk>` sechs `<unk>` `<unk>` `<unk>` und `<unk>` `<unk>`.

## 7. Ưu điểm, hạn chế và hướng cải thiện

*Các nhận định dưới đây được sinh tự động từ số liệu ở mục 4–5. Người thực hiện đọc lại cùng các ví dụ ở mục 5–6 và bổ sung nhận xét về lỗi dịch quan sát được.*

**Ưu điểm**

- Dịch đủ 8.079/8.079 câu, 1 bản dịch rỗng; 99,9% câu tự kết thúc bằng EOS.
- BLEU cao nhất ở nhóm câu nguồn 1-10 token (24,00).
- Tốc độ suy luận 89,8 câu/giây với greedy decoding.

**Hạn chế**

- 54,7% câu dịch chứa `<unk>` (5,75% số token sinh ra); `<unk>` luôn bị tính là sai khi chấm BLEU.
- BLEU giảm ở câu dài: nhóm 1-10 token đạt 24,00, nhóm >30 token còn 17,56.
- 816 câu (10,10%) có dấu hiệu lặp từ hoặc cụm từ.
- 6 câu chạm giới hạn độ dài mà chưa sinh EOS.
- Vocabulary cấp từ (word-level, 30.000 từ mỗi ngôn ngữ) chỉ bao phủ một phần từ vựng tiếng Đức vốn giàu từ ghép; nhiều từ có trong vocabulary nhưng xuất hiện quá ít nên mô hình khó học tốt.

**Hướng cải thiện** (cho nghiên cứu tiếp theo; không thay đổi mô hình đã đánh giá)

- BPE/subword tokenization (ví dụ SentencePiece) để tách từ ghép và từ hiếm thành các đơn vị nhỏ hơn, giúp giảm `<unk>` và tăng khả năng khái quát với từ hiếm.
- Beam search thay cho greedy decoding (nếu dùng, cần áp dụng thống nhất cho cả nhóm).

## 8. Kết luận riêng cho Transformer Main

Transformer Main (checkpoint best epoch 17) đạt **BLEU 19,65** (chrF 47,29) trên 8.079 câu Test IWSLT 2017 Anh → Đức với greedy decoding. Hạn chế chính quan sát được là token `<unk>` xuất hiện ở 54,7% câu dịch, gắn với vocabulary cấp từ. Kết quả này chưa được so sánh với Seq2Seq và Seq2Seq + Attention.

## 9. Thông tin tái lập

- SacreBLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF signature: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
- Phiên bản thư viện: python 3.13.16, torch 2.14.1+cu130, sacrebleu 2.6.0, sacremoses 0.2.0
- Thời điểm đánh giá: 2026-11-12 18:00:28
