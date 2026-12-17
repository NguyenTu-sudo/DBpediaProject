# Hướng dẫn chạy — DBpedia Hybrid Entity Retrieval (Nhóm 5)

Pipeline: **BM25 + Dense Retrieval → RRF → Cross-Encoder**, đánh giá trên DBpedia-Entity v2 (BEIR).
Năm notebook chạy trên Google Colab. Mọi dữ liệu và kết quả nằm trong một thư mục chung trên Google Drive: `DBpediaProject`.

## 1. Thứ tự chạy và phân công

| # | Notebook | Người chạy | Runtime Colab | Thời gian ước tính (full) | Cần có trước |
|---|---|---|---|---|---|
| 1 | `01_data_preparation.ipynb` | Trí (chạy 1 lần) | CPU, High-RAM nếu có | 20–40 phút | — |
| 2 | `02_bm25_baseline.ipynb` | Trí | CPU, **High-RAM** nếu có | 30–90 phút (build index lần đầu) | 01 |
| 3 | `03_dense_retrieval.ipynb` | Huy | **GPU T4** | 1–2 giờ encode (in ETA thực tế, chạy tiếp được nếu bị ngắt) | 01 |
| 4 | `04_hybrid_reranking.ipynb` | Tú | **GPU T4** | 5–15 phút | 02, 03 |
| 5 | `05_evaluation_analysis.ipynb` | Cả nhóm | CPU | vài phút | 04 |
| 6 | `06_demo.ipynb` (demo, không bắt buộc) | ai cần trình diễn | **GPU T4** | khởi động 5–15 phút | 01–04 |

Notebook 02 và 03 chỉ cần output của 01 và độc lập với nhau, nên chạy song song được (hai người, hai phiên Colab).
Notebook 04 chỉ đọc file đã lưu, không cần biến trong bộ nhớ của notebook khác.
Thời gian full là ước tính thô; con số thực tế được ghi trong `run_meta.json` và `index_meta.json`.

**Luôn chạy `RUN_MODE = "smoke"` cho cả 5 notebook trước** (khoảng 10 truy vấn, ~20 nghìn tài liệu, xong trong vài phút).
Khi smoke chạy hết không lỗi thì mới đổi sang `"full"`. Smoke ghi vào `DBpediaProject/_smoke/` nên không ghi đè kết quả full.

## 2. Chuẩn bị thư mục trên Google Drive

1. **Một người** (ví dụ Trí) tạo thư mục `DBpediaProject` trong *Drive của tôi*. Không cần tạo thư mục con, notebook tự tạo.
2. Chuột phải → *Chia sẻ* → thêm email từng thành viên với quyền **Người chỉnh sửa (Editor)**. Quyền Viewer không ghi được kết quả.
3. Mỗi thành viên còn lại mở *Được chia sẻ với tôi* → chuột phải `DBpediaProject` → *Sắp xếp* → **Thêm lối tắt vào Drive** (*Add shortcut to My Drive*) → chọn *Drive của tôi*.
   Nếu không tạo lối tắt, Colab không thấy thư mục trong `/content/drive/MyDrive/`.
4. Nếu nhóm dùng **Shared drive**, đặt thư mục trong Shared drive và sửa
   `PROJECT_DIR = "/content/drive/Shareddrives/<tên shared drive>/DBpediaProject"` ở mọi notebook.

Khi chạy, notebook tự mount Drive và hỏi quyền truy cập ở lần đầu. Không có tên tài khoản nào được ghi cứng trong code.

## 3. Dung lượng Drive cần có

Các con số dưới đây được ngoại suy tuyến tính từ lần chạy smoke (20.794 tài liệu) lên 4.635.922 tài liệu, trừ `data/raw` là số đo thật.

| Thư mục | Nội dung | Ước tính (full) |
|---|---|---|
| `data/raw/` | parquet corpus + queries + qrels gốc | **0,94 GB** (đo thật) |
| `data/processed/` | `corpus.parquet` (title, text, search_text) + tsv + manifest | ~1,5 GB |
| `artifacts/bm25_index/` | ma trận BM25 dạng CSC, vocab, entity_ids | ~1–1,5 GB |
| `artifacts/dense_index/chunks/` | embedding float16 (4,6M × 384 × 2 byte) | ~3,6 GB |
| `artifacts/dense_index/index.faiss` | `sq_fp16`: ~3,6 GB · `flat_ip`: ~7,1 GB | ~3,6 GB |
| `artifacts/dense_index/entity_ids.npy` | vị trí → entity_id | ~0,15 GB |
| `artifacts/reranker/` | cache model Cross-Encoder | ~0,09 GB |
| `results/` | run, latency, đánh giá | < 0,1 GB |
| `_smoke/` | bản thu nhỏ của tất cả các mục trên | ~0,15 GB |
| **Tổng** | | **~11–12 GB** (nên còn trống ≥ 15 GB) |

Lưu ý:
- Trong *Drive của tôi*, dung lượng được trừ vào **tài khoản của người tạo ra file** (người chạy notebook), không phải chủ thư mục. Người chạy 03 cần trống khoảng 7,5 GB, người chạy 01–02 khoảng 4 GB. Nếu dùng Shared drive thì dung lượng được trừ vào Shared drive.
- Gói Drive miễn phí có 15 GB. Khi `index.faiss` và `index_meta.json` đã được tạo và 03 chạy xong, có thể xóa `artifacts/dense_index/chunks/` để giải phóng khoảng 3,6 GB. Sau khi xóa thì không còn resume được, và muốn build lại index phải encode lại từ đầu.

## 4. Các biến cần sửa ở ô cấu hình (ô code đầu tiên của mỗi notebook)

| Biến | Notebook | Khi nào cần sửa |
|---|---|---|
| `PROJECT_DIR` | tất cả | Khi thư mục không nằm ở `/content/drive/MyDrive/DBpediaProject` (ví dụ Shared drive) |
| `RUN_MODE` | tất cả | `"smoke"` để chạy thử, `"full"` để chạy thật. **Cả 5 notebook phải dùng cùng một giá trị** |
| `FORCE_REBUILD` | 01–04 | `True` để tạo lại artifact dù đã có và hợp lệ. Biến này không bao giờ xóa `data/raw/` |
| `SMOKE_N_QUERIES`, `SMOKE_N_EXTRA_DOCS`, `SEED` | 01 | Kích thước tập smoke (mặc định 10 truy vấn, 20.000 tài liệu thêm, seed 42) |
| `CORPUS_BATCH_SIZE` | 01 | Giảm nếu hết RAM khi xử lý corpus |
| `K1`, `B` | 02 | Tham số BM25 (đã chốt 0.9 / 0.4) |
| `TOKENIZE_BATCH_SIZE` | 02 | Giảm nếu hết RAM khi tokenize |
| `MODEL_NAME`, `MAX_SEQ_LENGTH` | 03 | Đã chốt MiniLM, 256 |
| `ENCODE_BATCH_SIZE` | 03 | Giảm (128, 64) nếu GPU báo *CUDA out of memory* |
| `INDEX_TYPE` | 03 | `"sq_fp16"` (mặc định, ~3,6 GB) hoặc `"flat_ip"` (~7,1 GB) |
| `RRF_K`, `RERANK_TOP_N` | 04 | Đã chốt 60 / 100. Nếu tune thì chỉ dùng split `validation` |
| `CE_BATCH_SIZE` | 04 | Giảm nếu GPU hết bộ nhớ |
| `MAIN_SPLIT`, `ALPHA`, `N_EXAMPLE_QUERIES` | 05 | Split của bảng chính (`test`), mức ý nghĩa, số truy vấn phân tích |

`TOP_K = 100` và `N_WARMUP = 5` nên giữ nguyên để các notebook nhất quán.

## 5. Gom kết quả khi 02 và 03 chạy trên Drive của hai người khác nhau

Cách đơn giản nhất là cả nhóm dùng chung một thư mục `DBpediaProject` qua lối tắt (mục 2); khi đó không cần gom gì.
Nếu ai đó phải chạy trên bản sao riêng của mình (ví dụ Huy dùng `MyDrive/DBpediaProject_Huy` vì thiếu dung lượng):

1. Bản sao riêng phải có **cùng** `data/processed/` với thư mục chung. Copy nguyên thư mục `data/processed/` từ thư mục chung sang, không chạy lại 01 ở bản sao (chạy lại có thể cho fingerprint khác).
2. Chạy 03 với `PROJECT_DIR` trỏ tới bản sao riêng.
3. Copy **nguyên thư mục** `results/dense/` (gồm `run.tsv`, `latency.tsv`, `run_meta.json`) vào `DBpediaProject/results/dense/` của thư mục chung. Không cần copy `artifacts/dense_index/`.
   Với BM25 thì làm tương tự với `results/bm25/`. Với smoke, đường dẫn là `_smoke/results/...`.
4. Notebook 04 tự kiểm tra `corpus_fingerprint` và `query_fingerprint` trong `run_meta.json` của hai nguồn. Nếu không khớp, notebook dừng và báo nguồn nào cần chạy lại.

## 6. Chạy trên máy local (không phải Colab)

Khi không chạy trên Colab, notebook bỏ qua bước mount Drive và dùng `DBpediaProject_local/` ở gốc repo. Thư mục này đã có trong `.gitignore`.
**Không chạy `RUN_MODE = "full"` trên máy local.**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv nbformat nbconvert ipykernel pandas pyarrow huggingface_hub gradio==6.33.1 \
    bm25s==0.3.17 PyStemmer==3.2.1 sentence-transformers faiss-cpu==1.16.1 ranx==0.3.21 matplotlib psutil tqdm \
    torch --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# chạy thử toàn bộ, output ghi ra thư mục tạm, không ghi đè notebook gốc
for n in 01_data_preparation 02_bm25_baseline 03_dense_retrieval 04_hybrid_reranking 05_evaluation_analysis 06_demo; do
  .venv/Scripts/python -m jupyter nbconvert --to notebook --execute notebooks/$n.ipynb --output-dir /tmp/nb_out --ExecutePreprocessor.timeout=-1
done
```

Đã kiểm thử với Python 3.12, pandas 3.1.2, pyarrow 26.0.1, sentence-transformers 6.3.0, torch 2.15 (CPU), faiss-cpu 1.16.1, bm25s 0.3.17, ranx 0.3.21.

**Sửa notebook:** sửa `tools/build_notebooks.py` rồi chạy `python tools/build_notebooks.py`. Không sửa trực tiếp file `.ipynb`, và không commit notebook có output.

## 7. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `Không tìm thấy PROJECT_DIR` | Chưa *Thêm lối tắt vào Drive*, hoặc thư mục nằm trong Shared drive (xem mục 2), hoặc gõ sai tên |
| `Thiếu file: .../manifest.json → Hãy chạy notebook 01` | Chưa chạy 01 với cùng `RUN_MODE`. Smoke và full dùng hai thư mục khác nhau |
| `manifest.json thuộc RUN_MODE=...` / `run_meta.run_mode = ...` | Các notebook đang đặt `RUN_MODE` khác nhau. Sửa cho thống nhất |
| `fingerprint không khớp manifest` | `data/processed/` đã bị tạo lại sau khi chạy 02/03. Chạy lại 02 (index BM25 tự build lại), 03 với `FORCE_REBUILD = True` (chunk cũ thuộc corpus cũ), rồi 04 |
| Colab crash / restart khi build BM25 (02) | Hết RAM. Chọn *High-RAM*, giảm `TOKENIZE_BATCH_SIZE`; nếu vẫn hết RAM thì dùng Pyserini (mục cuối notebook 02) và ghi lý do vào báo cáo |
| Colab ngắt giữa chừng khi encode (03) | Mở lại notebook và chạy lại từ đầu với `FORCE_REBUILD = False`. Các chunk đã xong được bỏ qua |
| `Chunk cũ ... khác cấu hình hiện tại` (03) | Đã đổi model, `MAX_SEQ_LENGTH`, `CHUNK_SIZE` hoặc corpus. Đặt `FORCE_REBUILD = True` để encode lại |
| `CUDA out of memory` | Giảm `ENCODE_BATCH_SIZE` (03) hoặc `CE_BATCH_SIZE` (04) |
| 03 báo "Không có GPU" | *Runtime → Change runtime type → T4 GPU*, rồi chạy lại từ đầu |
| 04 báo `Đầu vào chưa hợp lệ` | Đọc danh sách lỗi: thiếu `results/bm25` hoặc `results/dense`, khác fingerprint, thiếu truy vấn. Chạy lại notebook được chỉ ra hoặc copy đúng thư mục (mục 5) |
| Drive báo hết dung lượng | Xem mục 3. Có thể xóa `dense_index/chunks/` sau khi đã có `index.faiss` |
| Tải Hugging Face chậm hoặc bị giới hạn | Thêm `HF_TOKEN` vào *Secrets* của Colab, hoặc chờ rồi chạy lại. File đã tải xong không bị tải lại |
| `Transport endpoint is not connected` / đọc Drive rất chậm | Drive bị mất kết nối: *Runtime → Restart session* rồi chạy lại. 03 đã tự copy `index.faiss` về `/content` trước khi nạp |
| 05 dừng lâu ở ô import `ranx` lần đầu | `ranx` biên dịch numba (1–2 phút). Đây là bình thường |
| File copy từ Drive người khác "không thấy" | Chờ Drive đồng bộ xong, rồi *Runtime → Restart session* để Colab đọc lại thư mục |

## 8. Demo Gradio (`06_demo.ipynb`)

- Chạy sau khi đã có output của 01–04 (cùng `RUN_MODE`). Nên chọn **GPU T4**, cùng loại thiết bị với lúc chạy 03/04.
- Notebook nạp chỉ mục BM25, chỉ mục FAISS (copy sang `/content/` trước khi nạp), model dense và Cross-Encoder **một lần**, dùng đúng tham số đã lưu trong `bm25_meta.json`, `index_meta.json`, `run_meta.json`.
- `get_docs` đọc đúng các dòng cần: lần đầu notebook chép `corpus.parquet` thành file Arrow không nén trong `/content/demo_cache/` (full: vài GB trên ổ local của Colab, không tốn Drive), sau đó lấy dòng theo vị trí qua memory map.
- Trước khi mở giao diện, notebook so sánh top 10 của demo với `run.tsv`, `rrf_run.tsv`, `ce_run.tsv` trên vài truy vấn benchmark. Nếu khác, notebook dừng lại. Nguyên nhân thường gặp: thiết bị hoặc fp16 khác lúc chạy 03/04 (xem cảnh báo ở mục 3 của notebook), hoặc artifact đã bị tạo lại sau khi chạy 04.
- Ô cuối mở link `*.gradio.live` và chạy liên tục cho tới khi bấm Stop. Latency hiển thị trên giao diện chỉ để tham khảo; số liệu chính thức lấy từ notebook 05.
- Biến có thể sửa: `RERANK_TOP_N_OVERRIDE` (ví dụ 30 để chạy nhanh trên CPU; khi đó bước kiểm tra Cross-Encoder được bỏ qua), `VERIFY_N_QUERIES`, `LAUNCH_SHARE`.

## 9. Kết quả để viết báo cáo

Mọi con số cho báo cáo lấy từ `DBpediaProject/results/evaluation/` của lần chạy **full**, không lấy từ `_smoke/`:
- `metrics_test.csv` (bảng chính), `metrics_validation.csv`, `metrics_all.csv`
- `significance_*.csv` (paired t-test), `per_query_*.csv`
- `latency_summary.csv`, `metric_comparison.png`, `ndcg_vs_latency.png`
- `analysis.md` (bảng, nhận định tự động, truy vấn tiêu biểu, giả định)
