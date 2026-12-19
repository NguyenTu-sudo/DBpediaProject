# CLAUDE.md — DBpedia Hybrid Entity Retrieval (Nhóm 5, môn Truy vấn dữ liệu)

## Bối cảnh
Bài tập lớn: truy hồi thực thể DBpedia-Entity v2 (BEIR) bằng pipeline
**BM25 + Dense Retrieval → Reciprocal Rank Fusion (RRF) → Cross-Encoder rerank**.
Hai câu hỏi nghiên cứu:
1. Hybrid (BM25 + Dense + RRF) có tốt hơn BM25 và Dense riêng lẻ không?
2. Cross-Encoder có cải thiện thứ hạng cuối không, và tốn thêm bao nhiêu latency?

Sản phẩm là **5 notebook chạy trên Google Colab**, dữ liệu và kết quả nằm trên Google Drive chung.
Thời gian ít → ưu tiên chạy được end-to-end, số liệu đúng; không thêm tính năng ngoài phạm vi.

## Repo
```
notebooks/
  01_data_preparation.ipynb     tải + chuẩn hóa dữ liệu, manifest        (1 người, chạy 1 lần)
  02_bm25_baseline.ipynb        BM25 → results/bm25/                       [Trí]  CPU
  03_dense_retrieval.ipynb      embedding + FAISS → results/dense/        [Huy]  GPU
  04_hybrid_reranking.ipynb     RRF + Cross-Encoder → results/hybrid/     [Tú]   GPU
  05_evaluation_analysis.ipynb  metric, biểu đồ, phân tích → results/evaluation/
  06_demo.ipynb                 demo Gradio, chỉ đọc artifact 01–04, không ghi gì   GPU
  README_RUN.md                 hướng dẫn chạy cho cả nhóm
tools/
  build_notebooks.py            script nbformat sinh các notebook (sửa ở đây rồi chạy lại, không sửa .ipynb trực tiếp;
                                `python tools/build_notebooks.py 06_demo.ipynb` để chỉ sinh một notebook)
CLAUDE.md
```
Ngoài 06_demo (demo, không tham gia đánh giá), không tạo thêm notebook; không tách thành package `src/`. Mỗi notebook phải chạy độc lập, chỉ đọc artifact từ ổ đĩa.

## Thư mục runtime trên Drive (`PROJECT_DIR`, mặc định `/content/drive/MyDrive/DBpediaProject`)
```
data/raw/  data/processed/{corpus.parquet, queries.tsv, qrels.tsv, manifest.json}
artifacts/bm25_index/  artifacts/dense_index/{chunks/, index.faiss, entity_ids.npy, index_meta.json}  artifacts/reranker/
results/bm25/  results/dense/  results/hybrid/  results/evaluation/
_smoke/        bản sao cùng cấu trúc cho RUN_MODE="smoke"
```
Khi chạy local (không phải Colab) dùng `./DBpediaProject_local` và bỏ qua mount Drive.

## Hợp đồng dữ liệu (không đổi nếu chưa báo cả nhóm)
- corpus: `entity_id, title, text, search_text` (search_text = title + ". " + text)
- queries: `query_id, query_text, split` · qrels: `query_id, entity_id, relevance, split` (giữ cả relevance 0)
- run: `query_id, entity_id, rank, score, method` (TSV, rank từ 1, top 100)
- latency: `query_id, method, latency_seconds, device`
- Mỗi thư mục kết quả có `run_meta.json` chứa tham số + `corpus_fingerprint` + `query_fingerprint`.
- ID luôn là chuỗi, đọc file với `dtype=str`. ID DBpedia có dấu phẩy → dùng TSV/Parquet, không dùng CSV cho file có ID.

## Quy tắc khi làm việc
- Trả lời bằng **tiếng Việt**; code và tên biến tiếng Anh; markdown trong notebook tiếng Việt.
- Viết notebook bằng một script Python dùng `nbformat` (không sửa JSON bằng tay), validate bằng `nbformat.validate`, lưu notebook **không có output**.
- Sau khi sửa notebook: chạy lại toàn bộ 01→06 ở `RUN_MODE="smoke"` bằng `jupyter nbconvert --to notebook --execute` (output ghi ra thư mục tạm, không ghi đè notebook gốc).
- Không bao giờ chạy chế độ `full` trên máy local (4,6M tài liệu) trừ khi được yêu cầu.
- Không bịa số liệu; mọi con số cho báo cáo lấy từ `results/evaluation/`.
- Không tune tham số trên split `test`. Nếu tune (RRF_K, RERANK_TOP_N) thì dùng `validation`.
- Không fine-tune model. Không thêm Elasticsearch, vector DB, LangChain, Streamlit.

## Chi tiết kỹ thuật đã chốt
- Data: `BeIR/dbpedia-entity` (corpus, queries) + `BeIR/dbpedia-entity-qrels` (validation, test). Ghi số thực tế, không giả định 467.
- BM25: `bm25s` + `PyStemmer`, k1=0.9, b=0.4; fallback Pyserini nếu Colab hết RAM.
- Dense: `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`, 384 chiều, normalize, inner product; chunk float16 có resume; FAISS `IndexScalarQuantizer(QT_fp16)` mặc định.
- RRF: `1/(60 + rank)`, cộng trên 2 nguồn, tie-break theo entity_id.
- Rerank: `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 100 ứng viên (≤100 → Recall@100 không đổi; nói rõ trong phân tích).
- Đánh giá: `ranx`; relevant = relevance ≥ 1 cho MRR/Recall; NDCG dùng nhãn 0/1/2; bảng chính trên split `test`, kèm `validation`; paired t-test.
- Latency: batch 1, sau warm-up 5 query, không tính thời gian nạp; `torch.cuda.synchronize()` khi dùng GPU; ghi device.

## Phân công
| Thành viên | Phần |
|---|---|
| Vũ Minh Trí | 01, 02 |
| Hà Ngọc Huy | 03 |
| Nguyễn Văn Tuấn Tú | 04 |
| Cả nhóm | 05, báo cáo |
