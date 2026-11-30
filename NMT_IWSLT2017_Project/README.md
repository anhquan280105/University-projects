# **Neural Machine Translation — IWSLT2017 EN-DE**

> Nghiên cứu, xây dựng, huấn luyện, đánh giá và triển khai các mô hình dịch máy nơ-ron từ tiếng Anh sang tiếng Đức trên bộ dữ liệu IWSLT2017.

---

## **1\. Giới thiệu dự án**

Dự án tập trung nghiên cứu bài toán **Neural Machine Translation (NMT)** — dịch máy sử dụng mạng nơ-ron sâu, với nhiệm vụ chuyển đổi văn bản từ tiếng Anh (English) sang tiếng Đức (German).

Ba kiến trúc được lựa chọn nghiên cứu bao gồm:

* Seq2Seq LSTM không sử dụng Attention.  
* Seq2Seq LSTM kết hợp Bahdanau Attention.  
* Transformer Encoder–Decoder.

Toàn bộ các mô hình được xây dựng bằng PyTorch và huấn luyện từ đầu (Training from Scratch), không sử dụng mô hình dịch máy đã được huấn luyện trước.

Dự án bao gồm quy trình hoàn chỉnh từ thu thập dữ liệu, tiền xử lý, kỹ thuật đặc trưng, xây dựng kiến trúc, huấn luyện, đánh giá đến triển khai sản phẩm thực tế dưới dạng ứng dụng Desktop có tên **NMT Studio v2.0**.

---

## **2\. Mục tiêu nghiên cứu**

### **2.1. Mục tiêu tổng quát**

Xây dựng hệ thống dịch máy Anh – Đức dựa trên các kiến trúc Deep Learning, đồng thời phân tích và so sánh hiệu quả của các mô hình trong những điều kiện thực nghiệm khác nhau.

### **2.2. Mục tiêu cụ thể**

* Xây dựng pipeline xử lý dữ liệu song ngữ EN-DE.  
* Thực hiện phân tích khám phá dữ liệu (EDA).  
* Xây dựng vocabulary và biểu diễn dữ liệu văn bản dưới dạng số.  
* Xây dựng ba kiến trúc dịch máy từ đầu.  
* Huấn luyện và lựa chọn checkpoint tốt nhất.  
* Đánh giá chất lượng dịch bằng BLEU và chrF.  
* Phân tích ảnh hưởng của độ dài câu đến chất lượng dịch.  
* Nghiên cứu ảnh hưởng của quy mô dữ liệu huấn luyện.  
* So sánh số lượng tham số và tốc độ suy luận.  
* Phân tích các lỗi dịch thuật và quá trình giải mã.  
* Triển khai ứng dụng Desktop có khả năng hoạt động ngoại tuyến.

### **2.3. Câu hỏi nghiên cứu**

**RQ1:** Cơ chế Attention cải thiện chất lượng dịch của mô hình Seq2Seq LSTM như thế nào, đặc biệt đối với các câu có độ dài khác nhau?

**RQ2:** Hiệu quả của các kiến trúc dịch máy thay đổi như thế nào khi quy mô dữ liệu huấn luyện tăng lên?

---

## **3\. Thành viên và phân công nhiệm vụ**

| Thành viên | Nhiệm vụ chính |
| :---- | :---- |
| Nhung | Xây dựng, huấn luyện và đánh giá Seq2Seq LSTM không Attention |
| Khải | Xây dựng, huấn luyện và đánh giá Seq2Seq LSTM kết hợp Bahdanau Attention |
| Đạt | Xây dựng, huấn luyện và đánh giá Transformer Main |
| Quân | Xử lý dữ liệu, xây dựng pipeline dùng chung, tổng hợp thực nghiệm, đánh giá so sánh và triển khai NMT Studio |

Mã nguồn, cấu hình, checkpoint và kết quả thực nghiệm của từng thành viên được lưu trữ riêng trong thư mục `members/`, nhằm bảo đảm khả năng truy xuất và tái lập kết quả nghiên cứu.

---

## **4\. Bộ dữ liệu**

### **4.1. Thông tin chung**

| Thuộc tính | Giá trị |
| :---- | :---- |
| Dataset | IWSLT2017 |
| Bài toán | Neural Machine Translation |
| Ngôn ngữ nguồn | English (EN) |
| Ngôn ngữ đích | German (DE) |
| Loại dữ liệu | Parallel Corpus |
| Định dạng lưu trữ | JSONL |
| Phương pháp học | Supervised Learning |

Nguồn tham khảo:

* [IWSLT — International Workshop on Spoken Language Translation](https://iwslt.org/2017/)  
* [Hugging Face Datasets](https://huggingface.co/datasets)

### **4.2. Phân chia dữ liệu**

| Tập dữ liệu | Số cặp câu | Mục đích |
| :---- | :---- | :---- |
| Training | 206.112 | Huấn luyện mô hình |
| Validation | 888 | Theo dõi huấn luyện và lựa chọn checkpoint |
| Testing | 8.079 | Đánh giá chất lượng dịch |
| **Tổng cộng** | **215.079** |  |

Các tập dữ liệu được lưu trữ và xử lý độc lập nhằm hạn chế hiện tượng rò rỉ dữ liệu (Data Leakage).

### **4.3. Tiền xử lý dữ liệu**

Quy trình tiền xử lý bao gồm:

* Kiểm tra cấu trúc dữ liệu JSONL.  
* Kiểm tra bản ghi lỗi và câu rỗng.  
* Chuẩn hóa Unicode theo NFC.  
* Chuẩn hóa khoảng trắng.  
* Giữ nguyên chữ hoa, chữ thường và dấu câu.  
* Thống kê độ dài câu tiếng Anh và tiếng Đức.  
* Phân tích các cặp câu trùng lặp.  
* Lưu dữ liệu sau tiền xử lý riêng biệt với dữ liệu gốc.

### **4.4. Feature Engineering**

| Thành phần | Phương pháp |
| :---- | :---- |
| Tokenization | MosesTokenizer |
| Thư viện Tokenization | Sacremoses |
| Vocabulary | Word-level Vocabulary |
| Maximum Vocabulary Size | 30.000 token thường/ngôn ngữ |
| Minimum Frequency | 2 |
| Encoding | Token-to-ID |
| Padding | Dynamic Padding |
| Masking | Boolean Mask |
| Vocabulary Source | Training Set |

Vocabulary chỉ được xây dựng từ tập Training.

Các token đặc biệt:

| Token | ID | Chức năng |
| :---- | :---- | :---- |
| `<pad>` | 0 | Padding |
| `<unk>` | 1 | Từ không có trong vocabulary |
| `<bos>` | 2 | Bắt đầu câu |
| `<eos>` | 3 | Kết thúc câu |

Câu nguồn được bổ sung EOS, trong khi câu đích được bổ sung BOS và EOS.

---

## **5\. Kiến trúc mô hình**

### **5.1. Seq2Seq LSTM — Without Attention**

Mô hình Encoder–Decoder sử dụng Long Short-Term Memory (LSTM).

```
English Sentence
        ↓
     Embedding
        ↓
   LSTM Encoder
        ↓
  Context Vector
        ↓
   LSTM Decoder
        ↓
    Linear Layer
        ↓
 German Sentence
```

Đặc điểm:

* Sử dụng LSTM cho Encoder và Decoder.  
* Biểu diễn thông tin câu nguồn thông qua trạng thái của Encoder.  
* Không sử dụng cơ chế Attention.  
* Đóng vai trò Baseline Model.  
* Có hạn chế khi xử lý câu dài và thông tin phức tạp.

### **5.2. Seq2Seq LSTM — Bahdanau Attention**

Mô hình Encoder–Decoder LSTM được mở rộng bằng cơ chế Additive Attention do Bahdanau và cộng sự đề xuất.

```
English Sentence
        ↓
     Embedding
        ↓
   LSTM Encoder
        ↓
 Encoder Hidden States
        ↓
 Bahdanau Attention ← Decoder State
        ↓
 Dynamic Context Vector
        ↓
   LSTM Decoder
        ↓
 German Sentence
```

Đặc điểm:

* Tính trọng số Attention tại mỗi bước giải mã.  
* Cho phép Decoder tiếp cận các trạng thái của Encoder.  
* Hạn chế điểm nghẽn của context vector cố định.  
* Cải thiện khả năng khai thác thông tin từ câu nguồn.

### **5.3. Transformer Main**

Mô hình Transformer Encoder–Decoder dựa trên cơ chế Attention.

```
English Sentence
        ↓
Embedding + Positional Encoding
        ↓
 Transformer Encoder
        ↓
 Encoder Representation
        ↓
 Transformer Decoder
        ↓
 Linear + Token Prediction
        ↓
 German Sentence
```

Các thành phần chính:

* Token Embedding.  
* Positional Encoding.  
* Multi-Head Self-Attention.  
* Masked Self-Attention.  
* Encoder–Decoder Cross-Attention.  
* Feed-Forward Network.  
* Layer Normalization.  
* Residual Connection.

Transformer sử dụng Attention thay cho mạng hồi tiếp trong kiến trúc chính.

---

## **6\. Quy trình thực hiện dự án**

```
flowchart TD
    A["Step 1: Data Collection"] --> B["Step 2: Data Preprocessing"]
    B --> C["Step 3: EDA & Feature Engineering"]
    C --> D["Step 4: Model Development"]

    D --> E1["Seq2Seq LSTM"]
    D --> E2["LSTM Bahdanau"]
    D --> E3["Transformer Main"]

    E1 --> F["Step 5: Model Training"]
    E2 --> F
    E3 --> F

    F --> G["Step 6: Evaluation & Comparison"]
    G --> H["Model Loading & Inference"]
    H --> I["Export Model Bundle"]
    I --> J["Step 7: NMT Studio v2.0"]
    J --> K["Windows Portable Application"]
```

&nbsp;

| Bước | Nội dung | Trạng thái |
| :---- | :---- | :---- |
| 1 | Tìm hiểu bài toán và thu thập dữ liệu | ✅ Completed |
| 2 | Tiền xử lý dữ liệu | ✅ Completed |
| 3 | EDA và Feature Engineering | ✅ Completed |
| 4 | Xây dựng kiến trúc mô hình | ✅ Completed |
| 5 | Huấn luyện mô hình | ✅ Completed |
| 6 | Đánh giá và so sánh mô hình | ✅ Completed |
| 7 | Triển khai ứng dụng Desktop thử nghiệm | ✅ Completed |

---

## **7\. Kết quả thực nghiệm**

### **7.1. Kết quả huấn luyện**

| Mô hình | Parameters | Best Epoch | Best Validation Loss |
| :---- | :---- | :---- | :---- |
| Seq2Seq LSTM | 38.110.516 | 13 | 3.64172 |
| LSTM Bahdanau | 55.045.940 | 14 | 2.85675 |
| Transformer Main | 62.299.444 | 17 | **2.26197** |

Transformer Main đạt Validation Loss thấp nhất trong các lần huấn luyện chính thức của dự án.

### **7.2. Kết quả đánh giá ban đầu**

Các kết quả dưới đây được ghi nhận từ quy trình đánh giá riêng của từng thành viên.

| Mô hình | Decoding Strategy | Original BLEU |
| :---- | :---- | :---- |
| Seq2Seq LSTM | Beam Search (k \= 4\) | 14.8192 |
| LSTM Bahdanau | Greedy Search | **21.6738** |
| Transformer Main | Greedy Search | 19.6500 |

Do khác biệt về chiến lược giải mã và cách tái tạo Reference, các điểm BLEU ban đầu không được sử dụng như một phép so sánh hoàn toàn đồng nhất giữa các kiến trúc.

### **7.3. Kết quả đánh giá theo Reference chung**

Nhóm thực hiện tổng hợp các bản dịch trên cùng tập Test và tính lại chỉ số dựa trên Reference chung.

| Mô hình | BLEU ↑ | chrF ↑ |
| :---- | :---- | :---- |
| Seq2Seq LSTM | 8.6780 | 27.6763 |
| LSTM Bahdanau | 14.9837 | 39.2812 |
| Transformer Main | **19.6452** | **47.2930** |

**Biểu đồ so sánh BLEU:**

```
xychart-beta
    title "BLEU Score - Common Reference"
    x-axis ["LSTM", "Bahdanau", "Transformer"]
    y-axis "BLEU Score" 0 --> 25
    bar [8.6780, 14.9837, 19.6452]
```

**Biểu đồ so sánh chrF:**

```
xychart-beta
    title "chrF Score - Common Reference"
    x-axis ["LSTM", "Bahdanau", "Transformer"]
    y-axis "chrF Score" 0 --> 50
    bar [27.6763, 39.2812, 47.2930]
```

Transformer Main đạt BLEU và chrF cao nhất khi sử dụng Reference chung.

Tuy nhiên, chiến lược giải mã giữa các mô hình vẫn khác nhau. Do đó, kết quả phản ánh hiệu quả của các hệ thống dịch trong điều kiện thực nghiệm hiện tại, chưa cô lập hoàn toàn ảnh hưởng của kiến trúc mô hình.

### **7.4. Ảnh hưởng của Attention theo độ dài câu**

| Độ dài câu | Mức cải thiện BLEU của LSTM Bahdanau so với LSTM |
| :---- | :---- |
| 1–10 token | \+3.50 |
| 11–20 token | \+5.21 |
| 21–30 token | \+6.92 |
| Trên 30 token | \+7.54 |

Kết quả cho thấy mức cải thiện của hệ thống LSTM có Attention tăng theo nhóm độ dài câu trong thực nghiệm này.

Đây là bằng chứng thực nghiệm hỗ trợ nhận định rằng Attention có thể giúp khai thác thông tin tốt hơn đối với câu dài. Tuy nhiên, chưa thể quy toàn bộ mức cải thiện cho riêng cơ chế Attention do các cấu hình mô hình và giải mã chưa hoàn toàn đồng nhất.

### **7.5. Ảnh hưởng của quy mô dữ liệu**

Dự án khảo sát các quy mô dữ liệu huấn luyện:

* 3.000 cặp câu.  
* 20.000 cặp câu.  
* Toàn bộ tập Training.

Transformer Main ghi nhận Validation Loss thấp nhất tại các quy mô được khảo sát.

Kết quả này chỉ phản ánh phạm vi thí nghiệm của dự án, chưa đủ cơ sở để khẳng định Transformer luôn vượt trội trên mọi bộ dữ liệu hoặc mọi điều kiện huấn luyện.

### **7.6. Benchmark tốc độ suy luận trên CPU**

Điều kiện benchmark:

* CPU Inference.  
* 1 CPU Thread.  
* FP32.  
* Batch Size \= 1\.  
* Greedy Search.  
* Maximum Decoding Steps \= 60\.

| Mô hình | Mean Inference Latency |
| :---- | :---- |
| Seq2Seq LSTM | **124.82 ms** |
| LSTM Bahdanau | 200.15 ms |
| Transformer Main | 1252.14 ms |

&nbsp;

```
xychart-beta
    title "CPU Inference Latency"
    x-axis ["LSTM", "Bahdanau", "Transformer"]
    y-axis "Latency (ms)" 0 --> 1400
    bar [124.82, 200.15, 1252.14]
```

Seq2Seq LSTM có tốc độ suy luận trung bình nhanh nhất trong điều kiện benchmark đã thiết lập.

Transformer Main mang lại chất lượng dịch tốt hơn trong phép đánh giá Reference chung, nhưng có chi phí suy luận CPU cao hơn với cách triển khai hiện tại.

Kết quả tốc độ phụ thuộc vào phần cứng, độ dài câu, cấu hình giải mã và mức độ tối ưu của chương trình.

---

## **8\. NMT Studio v2.0**

**Neural Machine Translation Desktop Application**

NMT Studio là ứng dụng Desktop được xây dựng nhằm minh họa và triển khai kết quả nghiên cứu của dự án.

Ứng dụng tích hợp cả ba mô hình dịch máy, cho phép người dùng thực hiện dịch văn bản, so sánh mô hình, phân tích quá trình giải mã và theo dõi kết quả thực nghiệm trong cùng một giao diện.

### **8.1. Công nghệ phát triển**

| Công nghệ | Vai trò |
| :---- | :---- |
| Python | Ngôn ngữ phát triển |
| PyTorch | Model Loading và Inference |
| PySide6 | Giao diện Desktop |
| SQLite | Lưu trữ lịch sử dịch |
| Sacremoses | Tokenization và Detokenization |
| PyInstaller | Đóng gói ứng dụng Windows |

### **8.2. Các chức năng chính**

| Module | Chức năng |
| :---- | :---- |
| Translation | Dịch văn bản Anh – Đức |
| Compare Models | So sánh kết quả dịch của ba mô hình |
| Evaluation | Hiển thị các kết quả thực nghiệm |
| Decoding Analysis | Phân tích token và quá trình sinh câu |
| History | Quản lý lịch sử dịch |
| Settings | Cấu hình ứng dụng |
| About | Thông tin dự án và ứng dụng |

### **8.3. Tính năng nổi bật**

* Hỗ trợ ba kiến trúc dịch máy.  
* Dịch văn bản hoàn toàn ngoại tuyến.  
* So sánh bản dịch và tốc độ suy luận.  
* Phân tích Out-of-Vocabulary (OOV).  
* Thống kê UNK Token trong bản dịch.  
* Theo dõi quá trình sinh token.  
* Hiển thị xác suất dự đoán token.  
* Hỗ trợ Light Mode và Dark Mode.  
* Lưu lịch sử dịch bằng SQLite.  
* Nạp mô hình theo nhu cầu sử dụng.  
* Đóng gói thành ứng dụng Windows Portable.

### **8.4. Kiến trúc triển khai**

```
flowchart TD
    A["English Input"] --> B["PySide6 Desktop Interface"]
    B --> C["Text Preprocessing"]
    C --> D["MosesTokenizer"]
    D --> E["Vocabulary Encoding"]
    E --> F["Model Manager"]

    F --> G1["Seq2Seq LSTM"]
    F --> G2["LSTM Bahdanau"]
    F --> G3["Transformer Main"]

    G1 --> H["Autoregressive Decoding"]
    G2 --> H
    G3 --> H

    H --> I["Detokenization"]
    I --> J["German Translation"]
    J --> K["Translation History"]
    K --> L["SQLite Database"]
```

### **8.5. Phiên bản ứng dụng**

| Thuộc tính | Giá trị |
| :---- | :---- |
| Application Name | NMT Studio |
| Version | 2.0 |
| Platform | Windows |
| Distribution | Portable |
| Internet Requirement | Không yêu cầu khi dịch |
| Model Format | PyTorch Model Bundle |
| Project Status | Research Prototype |

Ứng dụng đã được đóng gói và kiểm thử dưới dạng EXE trên Windows bởi thành viên triển khai.

Đây là sản phẩm thử nghiệm phục vụ nghiên cứu và học tập, chưa phải hệ thống dịch máy thương mại.

---

## **9\. Cấu trúc thư mục dự án**

```
NMT_IWSLT2017_Project/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── members/
│   ├── dat/
│   ├── khai/
│   ├── nhung/
│   └── quan/
│
├── notebook/
│
├── Thử nghiệm mô hình (B4)/
│
├── checkpoints/
│
├── configs/
│
├── results/
│
├── src/
│   └── models/
│
├── Lộ trình và cấu trúc.txt
├── README.txt
└── README.md
```

9.1. Mô tả các thư mục

| Thư mục | Nội dung |
| :---- | :---- |
| `data/` | Dữ liệu gốc, dữ liệu tiền xử lý và dữ liệu đã mã hóa |
| `members/dat/` | Mã nguồn và thực nghiệm Transformer Main |
| `members/khai/` | Mã nguồn và thực nghiệm LSTM Bahdanau |
| `members/nhung/` | Mã nguồn và thực nghiệm Seq2Seq LSTM |
| `members/quan/` | Pipeline, tổng hợp đánh giá và triển khai ứng dụng |
| `notebook/` | Notebook thực hiện các bước nghiên cứu |
| `Thử nghiệm mô hình (B4)/` | Thử nghiệm kiến trúc mô hình |
| `checkpoints/` | Checkpoint còn được giữ tại thư mục dùng chung |
| `configs/` | Cấu hình huấn luyện |
| `results/` | Báo cáo, biểu đồ và kết quả thực nghiệm |
| `src/` | Mã nguồn Python dùng chung |

### **9.2. Quản lý checkpoint**

Các checkpoint chính thức được lưu trữ riêng theo từng thành viên.

**Seq2Seq LSTM:**

```
members/nhung/original/B5/checkpoints/
└── lstm_no_attention_nhung_official/
    └── best.pt
```

**LSTM Bahdanau:**

```
members/khai/original/B5/checkpoints/
└── lstm_attention_khai_official_rerun_20261114/
    └── best.pt
```

**Transformer Main:**

```
members/dat/original/checkpoints/
└── transformer/
    └── transformer_main/
        └── best.pt
```

Các checkpoint trùng lặp tại thư mục dùng chung được dọn dẹp sau khi đối chiếu SHA-256 với bản sao trong `members/`.

Khi chạy lại notebook cũ, cần kiểm tra và cập nhật đường dẫn checkpoint sang thư mục thành viên tương ứng nếu đường dẫn gốc không còn tồn tại.

---

## **10\. Cài đặt và sử dụng**

### **10.1. Tải dự án từ GitHub**

Yêu cầu cài đặt Git và Git LFS.

```
git lfs install
git clone https://github.com/YOUR_USERNAME/NMT_IWSLT2017_Project.git
cd NMT_IWSLT2017_Project
git lfs pull
```

Thay `YOUR_USERNAME` bằng tên chủ sở hữu repository.

Các checkpoint và tệp dữ liệu lớn được quản lý bằng Git Large File Storage khi repository đã được cấu hình Git LFS.

### **10.2. Môi trường nghiên cứu**

Các công cụ và thư viện chính:

* Python.  
* PyTorch.  
* NumPy.  
* Pandas.  
* Matplotlib.  
* Seaborn.  
* Sacremoses.  
* SacreBLEU.  
* TQDM.  
* PyYAML.  
* Jupyter Notebook.  
* Google Colab.

Cài đặt các thư viện cơ bản:

```
pip install numpy pandas matplotlib seaborn
pip install sacremoses sacrebleu tqdm pyyaml
pip install notebook
```

PyTorch cần được cài đặt phù hợp với hệ điều hành và phiên bản CUDA của môi trường.

Tham khảo: [PyTorch Installation](https://pytorch.org/get-started/locally/)

Để tái lập chính xác thực nghiệm, ưu tiên sử dụng phiên bản thư viện và cấu hình môi trường được ghi trong từng notebook hoặc artifact huấn luyện.

### **10.3. Chạy dự án trên Google Colab**

1. Tải hoặc sao chép dự án vào Google Drive.  
2. Mở notebook cần thực hiện bằng Google Colab.  
3. Mount Google Drive.  
4. Kiểm tra đường dẫn thư mục dự án.  
5. Lựa chọn CPU hoặc GPU phù hợp.  
6. Cài đặt các thư viện theo notebook.  
7. Thực thi các cell theo thứ tự.

```
from google.colab import drive
from pathlib import Path

drive.mount('/content/drive')

ROOT = Path(
    '/content/drive/MyDrive/NMT_IWSLT2017_Project'
)

print(ROOT.exists())
```

Khuyến nghị sử dụng GPU đối với quá trình huấn luyện mô hình.

### **10.4. Tái tạo NMT Studio**

Các notebook triển khai chính:

```
Step7_Model_Loading_and_Inference.ipynb

Step7_Export_Desktop_Model_Bundle.ipynb

Step7_Build_NMT_Studio_Desktop_App_v2.ipynb
```

Quy trình tái tạo:

1. Kiểm tra checkpoint và thực hiện Model Inference.  
2. Xuất các trọng số sang Model Bundle.  
3. Tái tạo mã nguồn ứng dụng Desktop.  
4. Tải mã nguồn và Model Bundle về Windows.  
5. Thiết lập môi trường.  
6. Kiểm thử ứng dụng.  
7. Đóng gói thành EXE.

Các artifact triển khai quan trọng:

```
NMT_Studio_Model_Bundle.zip
NMT_Studio_Source_v2.zip
```

### **10.5. Chạy ứng dụng từ mã nguồn trên Windows**

Giải nén mã nguồn ứng dụng và Model Bundle theo cấu trúc:

```
NMT_Studio/
├── nmt_studio/
├── model_bundle/
├── run_app.py
├── verify_local.py
├── requirements.txt
├── Setup_Windows.bat
├── Launch_NMT_Studio.bat
└── Build_EXE_Windows.bat
```

Chạy:

```
Setup_Windows.bat
```

Sau khi cài đặt môi trường thành công:

```
Launch_NMT_Studio.bat
```

Kiểm tra Model Bundle và các ca suy luận:

```
.venv\Scripts\python.exe verify_local.py
```

### **10.6. Đóng gói ứng dụng**

Chạy:

```
Build_EXE_Windows.bat
```

Cấu trúc ứng dụng sau khi đóng gói:

```
dist/
└── NMT_Studio/
    ├── NMT_Studio.exe
    ├── _internal/
    └── model_bundle/
```

Mở `NMT_Studio.exe` để sử dụng ứng dụng.

Cần giữ nguyên toàn bộ thư mục Portable, không sao chép riêng file EXE ra khỏi các thư mục runtime và Model Bundle đi kèm.

---

## **11\. Kiểm thử và nghiệm thu**

### **11.1. Model Inference**

| Hạng mục | Kết quả |
| :---- | :---- |
| Nạp ba mô hình | PASS |
| Kiểm tra Encoding tập Validation | 888/888 PASS |
| Inference Smoke Test | 24/24 PASS |
| CPU Benchmark | 72 lượt đo |
| Lỗi suy luận trong notebook | 0 |

### **11.2. Model Bundle**

| Hạng mục | Kết quả |
| :---- | :---- |
| Export Model Weights | PASS |
| Kiểm tra tính toàn vẹn trọng số | PASS |
| Đối chiếu Token ID sau Export | 24/24 PASS |
| Model Bundle Size | Khoảng 623,48 MB |

### **11.3. Desktop Application**

Các chức năng được nghiệm thu trên máy Windows của thành viên triển khai:

* Khởi động ứng dụng EXE.  
* Dịch bằng Seq2Seq LSTM.  
* Dịch bằng LSTM Bahdanau.  
* Dịch bằng Transformer Main.  
* Compare Models.  
* Evaluation Dashboard.  
* Decoding Analysis.  
* Translation History.  
* Light Mode và Dark Mode.  
* Offline Translation.  
* Khởi động lại ứng dụng.

Các kết quả trên xác nhận khả năng hoạt động của prototype trong môi trường đã kiểm thử, không bảo đảm tương thích với mọi cấu hình Windows.

---

## **12\. Kết luận nghiên cứu**

Thông qua quá trình xây dựng và đánh giá ba kiến trúc dịch máy, dự án ghi nhận:

* Seq2Seq LSTM không Attention có tốc độ suy luận CPU nhanh nhất trong benchmark hiện tại.  
* Bahdanau Attention cải thiện chất lượng dịch so với LSTM baseline trong các kết quả đánh giá đã tổng hợp.  
* Mức cải thiện của hệ thống có Attention tăng theo nhóm độ dài câu.  
* Transformer Main đạt Validation Loss thấp nhất.  
* Transformer Main đạt BLEU và chrF cao nhất khi sử dụng Reference chung.  
* Chất lượng dịch và tốc độ suy luận tồn tại sự đánh đổi.  
* Việc lựa chọn mô hình cần dựa trên mục tiêu sử dụng và tài nguyên tính toán.

NMT Studio giúp chuyển đổi kết quả nghiên cứu thành một sản phẩm minh họa có khả năng sử dụng trực tiếp, hỗ trợ phân tích sự khác biệt giữa các mô hình.

---

## **13\. Hạn chế của dự án**

Mặc dù các mục tiêu triển khai chính đã được thực hiện, dự án vẫn tồn tại những hạn chế:

* Vocabulary được xây dựng ở cấp độ từ (Word-level), dẫn đến hiện tượng OOV.  
* Mô hình gặp khó khăn khi dịch tên riêng và từ hiếm.  
* Một số bản dịch chứa UNK Token.  
* Có thể xuất hiện hiện tượng lặp từ.  
* Một số bản dịch bị mất thông tin hoặc kết thúc quá sớm.  
* Chất lượng dịch chưa đáp ứng yêu cầu sử dụng trong môi trường thương mại.  
* Các chiến lược giải mã giữa mô hình chưa được đồng nhất hoàn toàn.  
* Chưa thực hiện đầy đủ thí nghiệm trên nhiều random seed.  
* Chưa đánh giá toàn diện bằng các phương pháp đánh giá ngữ nghĩa hiện đại.  
* Tốc độ suy luận Transformer trên CPU còn hạn chế.  
* Ứng dụng Desktop mới được nghiệm thu trong môi trường kiểm thử cụ thể.

NMT Studio không nên được sử dụng như một công cụ thay thế cho dịch thuật chuyên nghiệp trong các tình huống quan trọng.

---

## **14\. Hướng phát triển**

* Áp dụng Byte Pair Encoding (BPE).  
* Sử dụng SentencePiece hoặc Subword Tokenization.  
* Nghiên cứu Beam Search cho cả ba mô hình.  
* Áp dụng Length Penalty.  
* Giảm hiện tượng lặp từ.  
* Cải thiện khả năng xử lý tên riêng.  
* Tăng quy mô dữ liệu huấn luyện.  
* Thực hiện thí nghiệm với nhiều random seed.  
* Bổ sung các chỉ số đánh giá như COMET.  
* Kết hợp đánh giá thủ công của con người.  
* Tối ưu Transformer bằng KV Cache.  
* Nghiên cứu Model Quantization.  
* Tối ưu tốc độ suy luận trên CPU và GPU.  
* Cải thiện giao diện và trải nghiệm người dùng.  
* Phát triển REST API hoặc ứng dụng Web.  
* Xem xét bổ sung bộ cài Windows khi sản phẩm hoàn thiện hơn.

---

## **15\. Công nghệ sử dụng**

| Nhóm công nghệ | Công cụ |
| :---- | :---- |
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP | Sacremoses |
| Data Processing | NumPy, Pandas |
| Data Visualization | Matplotlib, Seaborn |
| Evaluation | SacreBLEU, chrF |
| Development Environment | Google Colab, Jupyter Notebook |
| Desktop GUI | PySide6 |
| Database | SQLite |
| Application Packaging | PyInstaller |
| Version Control | Git, GitHub, Git LFS |

---

## **16\. Khả năng tái lập nghiên cứu**

Dự án tuân theo các nguyên tắc:

1. Không sử dụng mô hình dịch máy pretrained.  
2. Vocabulary chỉ được xây dựng từ tập Training.  
3. Sử dụng chung dữ liệu tiền xử lý cho các mô hình.  
4. Validation được sử dụng để lựa chọn checkpoint.  
5. Test được sử dụng cho mục đích đánh giá cuối.  
6. Giữ nguyên dữ liệu gốc.  
7. Lưu riêng mã nguồn và artifact của từng thành viên.  
8. Lưu trữ cấu hình và lịch sử huấn luyện.  
9. Phân biệt kết quả đánh giá gốc với kết quả tính lại.  
10. Kiểm tra checkpoint trước khi triển khai.  
11. Sử dụng SHA-256 để xác minh tính toàn vẹn và nội dung trùng lặp.  
12. Không chỉnh sửa kết quả thực nghiệm nhằm làm tăng chỉ số đánh giá.

---

## **17\. Tài liệu tham khảo**

1. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). **Sequence to Sequence Learning with Neural Networks.**  
   [https\://arxiv.org/abs/1409.3215](https://arxiv.org/abs/1409.3215)  
2. Bahdanau, D., Cho, K., & Bengio, Y. (2015). **Neural Machine Translation by Jointly Learning to Align and Translate.**  
   [https\://arxiv.org/abs/1409.0473](https://arxiv.org/abs/1409.0473)  
3. Vaswani, A., et al. (2017). **Attention Is All You Need.**  
   [https\://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)  
4. Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002). **BLEU: A Method for Automatic Evaluation of Machine Translation.**  
   [https\://aclanthology.org/P02-1040/](https://aclanthology.org/P02-1040/)  
5. Popović, M. (2015). **chrF: Character n-gram F-score for Automatic MT Evaluation.**  
   [https\://aclanthology.org/W15-3049/](https://aclanthology.org/W15-3049/)  
6. Post, M. (2018). **A Call for Clarity in Reporting BLEU Scores.**  
   [https\://arxiv.org/abs/1804.08771](https://arxiv.org/abs/1804.08771)  
7. International Workshop on Spoken Language Translation — IWSLT2017.  
   [https\://iwslt.org/2017/](https://iwslt.org/2017/)  
8. PyTorch Documentation.  
   [https\://docs.pytorch.org/](https://docs.pytorch.org/)  
9. SacreBLEU.  
   [https\://github.com/mjpost/sacrebleu](https://github.com/mjpost/sacrebleu)  
10. Qt for Python Documentation.  
    [https\://doc.qt.io/qtforpython-6/](https://doc.qt.io/qtforpython-6/)

---

## **18\. Bản quyền và mục đích sử dụng**

Dự án được phát triển phục vụ mục đích học tập, nghiên cứu và thực hiện bài tập lớn.

Quyền đối với mã nguồn và kết quả thực nghiệm thuộc về các thành viên thực hiện dự án theo thỏa thuận của nhóm.

Việc sử dụng, sao chép hoặc phân phối bộ dữ liệu phải tuân thủ các điều khoản của nguồn dữ liệu IWSLT2017 và các bên sở hữu nội dung liên quan.

Dự án chưa công bố giấy phép mã nguồn mở riêng. Việc công khai hoặc phân phối mã nguồn, trọng số và ứng dụng cần có sự thống nhất của các thành viên và tuân thủ các điều khoản liên quan.

---

## **19\. Trạng thái dự án**

| Hạng mục | Trạng thái |
| :---- | :---- |
| Data Collection | Completed |
| Data Preprocessing | Completed |
| Feature Engineering | Completed |
| Model Development | Completed |
| Model Training | Completed |
| Model Evaluation | Completed |
| Model Comparison | Completed |
| Inference Pipeline | Completed |
| Model Bundle | Completed |
| Desktop Application | Completed |
| Windows Portable EXE | Completed |
| Windows Installer | Postponed |
| Production Optimization | Future Work |

---

**NMT IWSLT2017 Project — English to German Neural Machine Translation**

**NMT Studio v2.0**

*From Data Preparation to Model Training, Evaluation and Desktop Deployment.*

Developed for academic and research purposes.

© 2026 — NMT IWSLT2017 Project Team.

&nbsp;