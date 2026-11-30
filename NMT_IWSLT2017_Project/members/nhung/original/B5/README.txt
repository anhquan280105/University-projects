NMT IWSLT 2017 PROJECT
======================

Bai toan:
Neural Machine Translation (English -> German)

Nguon dataset:
IWSLT/iwslt2017

Cau hinh:
iwslt2017-en-de

Cau truc:
- data/raw/: cac tap du lieu JSONL goc
- results/: bao cao, bang thong ke, mau du lieu va ket qua kiem chung
- IWSLT2017_Buoc1_Colab_Drive.ipynb: notebook thuc hien Buoc 1

Cac tap du lieu:
{
  "train": 206112,
  "test": 8079,
  "validation": 888
}

Kiem chung:
{
  "train": {
    "source_dataset_rows": 206112,
    "saved_jsonl_rows": 206112,
    "row_count_matches": true,
    "mismatched_records": 0,
    "first_mismatch_line": null,
    "invalid_json_lines": 0,
    "records_missing_en_or_de": 0,
    "records_with_empty_translation": 0,
    "file_size_bytes": 48850104,
    "sha256": "163c928411d53d527435c5a1ddaab7fcd159afe2684963782fda87bf0e1d0740",
    "exact_match_to_loaded_dataset": true
  },
  "validation": {
    "source_dataset_rows": 888,
    "saved_jsonl_rows": 888,
    "row_count_matches": true,
    "mismatched_records": 0,
    "first_mismatch_line": null,
    "invalid_json_lines": 0,
    "records_missing_en_or_de": 0,
    "records_with_empty_translation": 0,
    "file_size_bytes": 237804,
    "sha256": "a93ce54865e69cb9d07845f854eafc2c6717f130e6fcb42d4458991431e05f59",
    "exact_match_to_loaded_dataset": true
  },
  "test": {
    "source_dataset_rows": 8079,
    "saved_jsonl_rows": 8079,
    "row_count_matches": true,
    "mismatched_records": 0,
    "first_mismatch_line": null,
    "invalid_json_lines": 0,
    "records_missing_en_or_de": 0,
    "records_with_empty_translation": 0,
    "file_size_bytes": 1853530,
    "sha256": "45a69654a759953031d17f3f3d76761fc782ea6111915e008340688ffd558429",
    "exact_match_to_loaded_dataset": true
  }
}

Luu y:
- Notebook chi thuc hien thu thap va kiem tra ban dau.
- Chua tien xu ly sau va chua huan luyen mo hinh.
- Hay doc dieu khoan su dung cua dataset truoc khi phan phoi lai.
