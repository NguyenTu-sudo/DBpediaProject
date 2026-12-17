"""Sinh các notebook của project bằng nbformat (không sửa .ipynb bằng tay).

Chạy:  python tools/build_notebooks.py               # sinh tất cả
       python tools/build_notebooks.py 06_demo.ipynb # chỉ sinh notebook được nêu
Kết quả: notebooks/0*.ipynb (không có output, đã nbformat.validate).
"""
from pathlib import Path
import textwrap

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"


def md(text):
    return new_markdown_cell(textwrap.dedent(text).strip("\n"))


def code(text):
    return new_code_cell(textwrap.dedent(text).strip("\n"))


# ---------------------------------------------------------------------------
# Các ô dùng chung (được chép vào từng notebook vì mỗi notebook chạy độc lập)
# ---------------------------------------------------------------------------

CONFIG_HEAD = '''\
PROJECT_DIR = "/content/drive/MyDrive/DBpediaProject"  # sửa nếu thư mục nằm chỗ khác (xem README_RUN.md)
RUN_MODE = "smoke"        # "smoke" = chạy thử nhỏ (ghi vào PROJECT_DIR/_smoke/), "full" = chạy thật
FORCE_REBUILD = False     # True = tạo lại artifact dù đã tồn tại và hợp lệ
'''

ENV_MD = md('''
## Môi trường và đường dẫn
Ô dưới đây: phát hiện Colab hay máy local, mount Google Drive nếu cần, kiểm tra `PROJECT_DIR`,
chọn thư mục gốc theo `RUN_MODE` (smoke → `PROJECT_DIR/_smoke/`) và tạo các thư mục con.
`data/raw/` luôn nằm ở `PROJECT_DIR/data/raw/` (dùng chung cho smoke và full, chỉ đọc sau khi tải).
''')

ENV_CODE = code(r'''
import os, sys, json, time, csv, hashlib, platform, datetime, shutil, gc
from pathlib import Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive
    if not os.path.isdir("/content/drive/MyDrive"):
        drive.mount("/content/drive")
elif PROJECT_DIR.startswith("/content/"):
    # Không phải Colab: bỏ qua mount, dùng thư mục DBpediaProject_local ở gốc repo
    _cwd = Path.cwd()
    _repo_root = _cwd.parent if _cwd.name == "notebooks" else _cwd
    PROJECT_DIR = str(_repo_root / "DBpediaProject_local")
    Path(PROJECT_DIR).mkdir(parents=True, exist_ok=True)
    print("Không chạy trên Colab → dùng thư mục local:", PROJECT_DIR)

ROOT = Path(PROJECT_DIR)
if not ROOT.is_dir():
    raise FileNotFoundError(
        f"Không tìm thấy PROJECT_DIR = {PROJECT_DIR}\n"
        "Gợi ý:\n"
        "  • Thư mục DBpediaProject do người khác chia sẻ: vào Google Drive → 'Được chia sẻ với tôi' → chuột phải "
        "thư mục → 'Sắp xếp' → 'Thêm lối tắt vào Drive' (Add shortcut to My Drive), chọn 'Drive của tôi'. "
        "Sau đó thư mục mới hiện trong /content/drive/MyDrive/.\n"
        "  • Thư mục nằm trong Shared drive: đặt PROJECT_DIR = '/content/drive/Shareddrives/<tên shared drive>/DBpediaProject'.\n"
        "  • Kiểm tra chính tả, chữ hoa/thường của đường dẫn."
    )
if RUN_MODE not in ("smoke", "full"):
    raise ValueError('RUN_MODE phải là "smoke" hoặc "full"')
if RUN_MODE == "full" and not IN_COLAB:
    print("⚠️ RUN_MODE='full' trên máy local: 4,6 triệu tài liệu, rất lâu và tốn RAM.")

BASE = ROOT / "_smoke" if RUN_MODE == "smoke" else ROOT
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = BASE / "data" / "processed"
BM25_INDEX_DIR = BASE / "artifacts" / "bm25_index"
DENSE_INDEX_DIR = BASE / "artifacts" / "dense_index"
RERANKER_DIR = BASE / "artifacts" / "reranker"
RESULTS_DIR = BASE / "results"
BM25_RESULTS_DIR = RESULTS_DIR / "bm25"
DENSE_RESULTS_DIR = RESULTS_DIR / "dense"
HYBRID_RESULTS_DIR = RESULTS_DIR / "hybrid"
EVAL_DIR = RESULTS_DIR / "evaluation"

CORPUS_PATH = PROCESSED_DIR / "corpus.parquet"
QUERIES_PATH = PROCESSED_DIR / "queries.tsv"
QRELS_PATH = PROCESSED_DIR / "qrels.tsv"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

for _d in [RAW_DIR, PROCESSED_DIR, BM25_INDEX_DIR, DENSE_INDEX_DIR / "chunks", RERANKER_DIR,
           BM25_RESULTS_DIR, DENSE_RESULTS_DIR, HYBRID_RESULTS_DIR, EVAL_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

print("IN_COLAB  :", IN_COLAB)
print("RUN_MODE  :", RUN_MODE)
print("ROOT      :", ROOT)
print("BASE      :", BASE)
''')

INSTALL_MD = md('''
## Cài thư viện
Chỉ cài trên Colab các thư viện chưa có sẵn, ghim phiên bản đã kiểm thử. Thư viện có sẵn trên Colab
(pandas, pyarrow, torch, sentence-transformers, huggingface_hub, matplotlib, psutil) dùng bản của Colab;
phiên bản thực tế được ghi vào `run_meta.json`. Chạy local: cài trước theo README_RUN.md.
''')


def install_code(packages):
    pkgs = ", ".join(f'"{p}"' for p in packages)
    return code(f'''
PIP_PACKAGES = [{pkgs}]
if not PIP_PACKAGES:
    print("Không cần cài thêm gói nào.")
elif IN_COLAB:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP_PACKAGES], check=True)
    print("Đã cài:", PIP_PACKAGES)
else:
    print("Không phải Colab → bỏ qua cài đặt. Cần có sẵn:", PIP_PACKAGES)
''')


HELPERS_CODE = r'''
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm
from importlib import metadata as importlib_metadata


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def read_tsv(path):
    """Đọc TSV có header, mọi cột là chuỗi (ID DBpedia có dấu phẩy, ngoặc, dấu nháy)."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False,
                       quoting=csv.QUOTE_NONE, encoding="utf-8")


def write_tsv(df, path):
    """Ghi TSV UTF-8 có header, không quoting. Từ chối giá trị chứa tab/xuống dòng."""
    path = Path(path)
    df = df.astype(str)
    for col in df.columns:
        if df[col].str.contains(r"[\t\r\n]", regex=True).any():
            raise ValueError(f"Cột {col} chứa tab/xuống dòng, không ghi được TSV an toàn.")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(df.columns) + "\n")
        for row in df.itertuples(index=False, name=None):
            f.write("\t".join(row) + "\n")
    os.replace(tmp, path)


def require_files(paths, hint):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Thiếu file:\n  - " + "\n  - ".join(missing) + f"\n→ {hint}")


def sha256_of_strings(values, sort=True):
    h = hashlib.sha256()
    for v in (sorted(values) if sort else values):
        h.update(v.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def corpus_fingerprint_from_parquet(path):
    """sha256 của danh sách entity_id đã sắp xếp. Trả về (fingerprint, ids theo thứ tự trong file)."""
    ids = pq.read_table(path, columns=["entity_id"]).column("entity_id").to_pylist()
    return sha256_of_strings(ids), ids


def query_fingerprint(queries_df):
    keys = (queries_df["query_id"] + "\t" + queries_df["query_text"] + "\t" + queries_df["split"]).tolist()
    return sha256_of_strings(keys)


def qrels_fingerprint(qrels_df):
    keys = (qrels_df["query_id"] + "\t" + qrels_df["entity_id"] + "\t"
            + qrels_df["relevance"].astype(str) + "\t" + qrels_df["split"]).tolist()
    return sha256_of_strings(keys)


def lib_versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib_metadata.version(n)
        except importlib_metadata.PackageNotFoundError:
            out[n] = None
    return out


def runtime_info():
    info = {"python": platform.python_version(), "platform": platform.platform(), "in_colab": IN_COLAB}
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["cuda_available"] = None
        info["gpu_name"] = None
    return info
'''

CHECK_INPUTS_CODE = r'''
require_files([CORPUS_PATH, QUERIES_PATH, QRELS_PATH, MANIFEST_PATH],
              f"Hãy chạy notebook 01_data_preparation.ipynb trước với RUN_MODE='{RUN_MODE}'.")
manifest = read_json(MANIFEST_PATH)
if manifest.get("run_mode") != RUN_MODE:
    raise RuntimeError(f"manifest.json thuộc RUN_MODE='{manifest.get('run_mode')}', notebook đang chạy RUN_MODE='{RUN_MODE}'.")

queries = read_tsv(QUERIES_PATH)
t0 = time.time()
corpus_fp, corpus_ids = corpus_fingerprint_from_parquet(CORPUS_PATH)
query_fp = query_fingerprint(queries)
expected = manifest["fingerprints"]
problems = []
if corpus_fp != expected["corpus_fingerprint"]:
    problems.append("corpus_fingerprint không khớp manifest")
if query_fp != expected["query_fingerprint"]:
    problems.append("query_fingerprint không khớp manifest")
if len(corpus_ids) != manifest["counts"]["corpus_docs"]:
    problems.append("số tài liệu không khớp manifest")
if problems:
    raise RuntimeError("Dữ liệu trong data/processed/ không khớp manifest: " + "; ".join(problems)
                       + "\n→ Chạy lại 01_data_preparation.ipynb (FORCE_REBUILD=True).")
N_DOCS = len(corpus_ids)
print(f"Corpus: {N_DOCS:,} tài liệu | Queries: {len(queries):,} | fingerprint OK ({time.time() - t0:.1f}s)")
print("corpus_fingerprint:", corpus_fp[:16], "… | query_fingerprint:", query_fp[:16], "…")
'''

LATENCY_HELPER = r'''
def measure_per_query(query_items, search_fn, n_warmup, sync_fn=None, desc="query"):
    """Chạy search_fn cho từng query (batch = 1). Warm-up n_warmup query đầu (không tính),
    sau đó đo time.perf_counter() cho mọi query. sync_fn (vd torch.cuda.synchronize) gọi trước khi dừng đồng hồ."""
    for qid, qtext in query_items[:n_warmup]:
        search_fn(qid, qtext)
        if sync_fn:
            sync_fn()
    outputs, latencies = {}, {}
    for qid, qtext in tqdm(query_items, desc=desc):
        t0 = time.perf_counter()
        out = search_fn(qid, qtext)
        if sync_fn:
            sync_fn()
        latencies[qid] = time.perf_counter() - t0
        outputs[qid] = out
    return outputs, latencies


def hits_to_run_df(hits_by_query, method):
    """hits_by_query: {query_id: [(entity_id, score), ...]} đã xếp hạng. Trả về DataFrame theo hợp đồng run."""
    rows = []
    for qid, hits in hits_by_query.items():
        for rank, (eid, score) in enumerate(hits, start=1):
            rows.append((qid, eid, rank, repr(float(score)), method))
    return pd.DataFrame(rows, columns=["query_id", "entity_id", "rank", "score", "method"])


def latency_df(latencies, method, device):
    return pd.DataFrame([(qid, method, repr(float(s)), device) for qid, s in latencies.items()],
                        columns=["query_id", "method", "latency_seconds", "device"])
'''


def nb(cells, gpu=False):
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python"}
    notebook.metadata["colab"] = {"provenance": []}
    if gpu:
        notebook.metadata["accelerator"] = "GPU"
        notebook.metadata["colab"]["gpuType"] = "T4"
    return notebook


# ---------------------------------------------------------------------------
# 01 — Data preparation
# ---------------------------------------------------------------------------

def build_01():
    cells = [
        md('''
        # 01 · Chuẩn bị dữ liệu DBpedia-Entity v2 (BEIR)

        **Mục tiêu:** tải corpus, queries, qrels; kiểm tra; chuẩn hóa theo hợp đồng dữ liệu chung; ghi báo cáo chất lượng và `manifest.json` (kèm fingerprint) để các notebook 02–05 kiểm tra tính nhất quán.

        | | |
        |---|---|
        | **Đầu vào** | Hugging Face: [`BeIR/dbpedia-entity`](https://huggingface.co/datasets/BeIR/dbpedia-entity) (corpus, queries), [`BeIR/dbpedia-entity-qrels`](https://huggingface.co/datasets/BeIR/dbpedia-entity-qrels) (qrels) |
        | **Đầu ra** | `data/raw/` (bản tải gốc, không sửa) · `data/processed/{corpus.parquet, queries.tsv, qrels.tsv, manifest.json}` |
        | **Chạy trước** | không cần |
        | **Runtime Colab** | CPU (High-RAM nếu có) |
        | **Thời gian ước tính** | smoke: ~5–15 phút (lần đầu phải tải corpus ~1 GB) · full: ~20–40 phút |

        Smoke mode ghi vào `PROJECT_DIR/_smoke/data/processed/`; `data/raw/` dùng chung vì chỉ đọc.
        Nguồn: BEIR benchmark ([Thakur et al., 2021](https://arxiv.org/abs/2104.08663)), DBpedia-Entity v2 ([Hasibi et al., 2017](https://iai-group.github.io/DBpedia-Entity/)).
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD + '''
HF_CORPUS_REPO = "BeIR/dbpedia-entity"         # corpus + queries
HF_QRELS_REPO = "BeIR/dbpedia-entity-qrels"    # qrels
HF_REVISION = "main"       # có thể ghim một commit sha để tái lập chính xác
QRELS_SPLIT_NAMES = {"dev": "validation", "test": "test", "train": "train"}  # tên file qrels → tên split

SMOKE_N_QUERIES = 10         # smoke: số truy vấn (chia đều cho các split)
SMOKE_N_EXTRA_DOCS = 20_000  # smoke: số tài liệu ngẫu nhiên thêm ngoài tài liệu có trong qrels
SEED = 42                    # seed cố định cho việc chọn mẫu smoke
CORPUS_BATCH_SIZE = 200_000  # số dòng đọc mỗi lần khi xử lý corpus (giảm nếu thiếu RAM)
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code([]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + r'''

import pyarrow.compute as pc
print(lib_versions(["pandas", "pyarrow", "numpy", "huggingface_hub"]))
'''),
        md('''
        ## 1. Tải dữ liệu thô vào `data/raw/`
        Tải trực tiếp các file gốc (parquet, tsv) bằng `huggingface_hub`, ghim theo commit sha thực tế của dataset.
        Nếu `data/raw/download_meta.json` đã có và mọi file đúng kích thước thì bỏ qua (không tải lại, không ghi đè).
        `FORCE_REBUILD` **không** xóa `data/raw/`; muốn tải lại thì tự xóa thư mục đó.
        '''),
        code(r'''
from huggingface_hub import HfApi, hf_hub_download

DOWNLOAD_META_PATH = RAW_DIR / "download_meta.json"
RAW_SOURCES = [
    (HF_CORPUS_REPO, "dbpedia-entity", (".parquet",)),
    (HF_QRELS_REPO, "dbpedia-entity-qrels", (".tsv",)),
]


def raw_download_complete():
    if not DOWNLOAD_META_PATH.exists():
        return False
    meta = read_json(DOWNLOAD_META_PATH)
    for f in meta["files"]:
        p = RAW_DIR / f["local_path"]
        if not p.exists() or p.stat().st_size != f["size"]:
            return False
    return True


if raw_download_complete():
    download_meta = read_json(DOWNLOAD_META_PATH)
    print("data/raw/ đã đủ file, bỏ qua bước tải. Tải lúc:", download_meta["downloaded_at"])
else:
    api = HfApi()
    repos, files = {}, []
    for repo, subdir, suffixes in RAW_SOURCES:
        info = api.dataset_info(repo, revision=HF_REVISION, files_metadata=True)
        repos[repo] = {"url": f"https://huggingface.co/datasets/{repo}",
                       "revision_requested": HF_REVISION, "commit_sha": info.sha}
        for sib in info.siblings:
            if not sib.rfilename.endswith(suffixes):
                continue
            t0 = time.time()
            local = hf_hub_download(repo_id=repo, filename=sib.rfilename, repo_type="dataset",
                                    revision=info.sha, local_dir=str(RAW_DIR / subdir))
            size = Path(local).stat().st_size
            if sib.size is not None and size != sib.size:
                raise IOError(f"File {sib.rfilename} tải về sai kích thước ({size} ≠ {sib.size}).")
            files.append({"repo": repo, "filename": sib.rfilename, "local_path": f"{subdir}/{sib.rfilename}",
                          "size": size})
            print(f"  {repo}/{sib.rfilename}: {size / 1e6:,.1f} MB ({time.time() - t0:.0f}s)")
    download_meta = {"downloaded_at": now_iso(), "repos": repos, "files": files}
    write_json(download_meta, DOWNLOAD_META_PATH)

for repo, r in download_meta["repos"].items():
    print(f"{repo} @ {r['commit_sha']}")
'''),
        md('''
        ## 2. Kiểm tra metadata thực tế
        In số dòng, cột và split của từng file trước khi xử lý. Đề cương ghi 467 truy vấn; số thực tế lấy từ file tải về.
        Repo qrels có file `dev.tsv` và `test.tsv`; `dev` được đặt tên split là `validation` (theo quy ước của thư viện `datasets`).
        '''),
        code(r'''
corpus_files = sorted((f for f in download_meta["files"] if f["filename"].startswith("corpus/")), key=lambda f: f["filename"])
query_files = sorted((f for f in download_meta["files"] if f["filename"].startswith("queries/")), key=lambda f: f["filename"])
qrels_files = sorted((f for f in download_meta["files"] if f["filename"].endswith(".tsv")), key=lambda f: f["filename"])
if not (corpus_files and query_files and qrels_files):
    raise RuntimeError("Không tìm thấy đủ file corpus/queries/qrels trong data/raw/.")

raw_metadata = {}
for f in corpus_files + query_files:
    pf = pq.ParquetFile(RAW_DIR / f["local_path"])
    raw_metadata[f["filename"]] = {"rows": pf.metadata.num_rows, "columns": pf.schema_arrow.names}
    print(f"{f['filename']}: {pf.metadata.num_rows:,} dòng | cột {pf.schema_arrow.names}")
for f in qrels_files:
    df = read_tsv(RAW_DIR / f["local_path"])
    split = QRELS_SPLIT_NAMES.get(Path(f["filename"]).stem, Path(f["filename"]).stem)
    raw_metadata[f["filename"]] = {"rows": len(df), "columns": list(df.columns), "split": split,
                                   "n_queries": int(df.iloc[:, 0].nunique())}
    print(f"{f['filename']} → split '{split}': {len(df):,} dòng, {df.iloc[:, 0].nunique()} truy vấn | cột {list(df.columns)}")
'''),
        md('''
        ## 3. Qrels và queries
        - Qrels giữ nguyên mọi dòng (kể cả relevance = 0), không tạo/bỏ/sửa nhãn. Mỗi truy vấn phải thuộc đúng một split.
        - `split` của truy vấn lấy từ file qrels chứa nó. Truy vấn không có qrels thì không đưa vào `queries.tsv` (in ra số lượng).
        - Tab/xuống dòng trong `query_text` (nếu có) được thay bằng khoảng trắng để TSV an toàn.
        '''),
        code(r'''
qrels_parts = []
for f in qrels_files:
    split = QRELS_SPLIT_NAMES.get(Path(f["filename"]).stem, Path(f["filename"]).stem)
    df = read_tsv(RAW_DIR / f["local_path"])
    if list(df.columns) != ["query-id", "corpus-id", "score"]:
        raise ValueError(f"Cột qrels không như mong đợi: {list(df.columns)}")
    df = df.rename(columns={"query-id": "query_id", "corpus-id": "entity_id", "score": "relevance"})
    df["split"] = split
    qrels_parts.append(df)
qrels_all = pd.concat(qrels_parts, ignore_index=True)
qrels_all["relevance"] = qrels_all["relevance"].astype(int)

n_dup_qrels = int(qrels_all.duplicated(["query_id", "entity_id", "split"]).sum())
split_per_query = qrels_all.groupby("query_id")["split"].nunique()
multi_split = sorted(split_per_query[split_per_query > 1].index)
if multi_split:
    raise ValueError(f"{len(multi_split)} truy vấn xuất hiện ở nhiều split, ví dụ {multi_split[:5]}")
query_split = qrels_all.drop_duplicates("query_id").set_index("query_id")["split"]

q_raw = pa.concat_tables([pq.read_table(RAW_DIR / f["local_path"]) for f in query_files]).to_pandas()
if not {"_id", "text"} <= set(q_raw.columns):
    raise ValueError(f"Cột queries không như mong đợi: {list(q_raw.columns)}")
queries_all = pd.DataFrame({"query_id": q_raw["_id"].astype(str),
                            "query_text": q_raw["text"].fillna("").astype(str)})
n_query_ws_fixed = int(queries_all["query_text"].str.contains(r"[\t\r\n]", regex=True).sum())
queries_all["query_text"] = queries_all["query_text"].str.replace(r"[\t\r\n]+", " ", regex=True)
n_dup_query_ids = int(queries_all["query_id"].duplicated().sum())
queries_all = queries_all.drop_duplicates("query_id")
queries_all["split"] = queries_all["query_id"].map(query_split)
queries_without_qrels = sorted(queries_all.loc[queries_all["split"].isna(), "query_id"])
queries_all = queries_all[queries_all["split"].notna()].reset_index(drop=True)
qrels_queries_missing_text = sorted(set(qrels_all["query_id"]) - set(queries_all["query_id"]))

print(f"Queries trong file gốc: {len(q_raw):,} | có qrels: {len(queries_all):,} | không có qrels (bị loại): {len(queries_without_qrels)}")
print("Số truy vấn theo split:", queries_all["split"].value_counts().sort_index().to_dict())
print(f"Qrels: {len(qrels_all):,} dòng | dòng trùng (query, entity, split): {n_dup_qrels}")
print("Truy vấn có qrels nhưng không có text:", len(qrels_queries_missing_text))
print("query_text đã thay tab/xuống dòng:", n_query_ws_fixed, "| query_id trùng:", n_dup_query_ids)
'''),
        md('''
        ## 4. Chọn tập con (chỉ khi `RUN_MODE="smoke"`)
        Chọn `SMOKE_N_QUERIES` truy vấn (chia đều cho các split, chỉ lấy truy vấn có ít nhất 1 tài liệu relevance ≥ 1) với seed cố định.
        Corpus smoke = mọi tài liệu xuất hiện trong qrels của các truy vấn này + `SMOKE_N_EXTRA_DOCS` tài liệu ngẫu nhiên.
        '''),
        code(r'''
SMOKE_PARAMS = {"n_queries": SMOKE_N_QUERIES, "n_extra_docs": SMOKE_N_EXTRA_DOCS, "seed": SEED}

if RUN_MODE == "smoke":
    rng = np.random.default_rng(SEED)
    relevant_qids = set(qrels_all.loc[qrels_all["relevance"] >= 1, "query_id"])
    eligible = queries_all[queries_all["query_id"].isin(relevant_qids)]
    splits = sorted(eligible["split"].unique())
    chosen = []
    for i, s in enumerate(splits):
        n_take = SMOKE_N_QUERIES // len(splits) + (1 if i < SMOKE_N_QUERIES % len(splits) else 0)
        pool = np.array(sorted(eligible.loc[eligible["split"] == s, "query_id"]))
        chosen += rng.choice(pool, size=min(n_take, len(pool)), replace=False).tolist()
    queries = queries_all[queries_all["query_id"].isin(chosen)]
    qrels = qrels_all[qrels_all["query_id"].isin(chosen)]
else:
    queries, qrels = queries_all, qrels_all

queries = queries.sort_values(["split", "query_id"]).reset_index(drop=True)
qrels = qrels.sort_values(["split", "query_id", "entity_id"]).reset_index(drop=True)
print(f"Dùng {len(queries)} truy vấn, {len(qrels):,} dòng qrels.", queries["split"].value_counts().to_dict())
'''),
        md('''
        ## 5. Kiểm tra dữ liệu đã xử lý từ lần chạy trước
        Nếu `data/processed/` đã hợp lệ (đúng RUN_MODE, tham số smoke, revision nguồn, số dòng và fingerprint trong manifest)
        thì bỏ qua bước xử lý corpus, trừ khi `FORCE_REBUILD=True`.
        '''),
        code(r'''
def processed_is_valid():
    if not all(p.exists() for p in [CORPUS_PATH, QUERIES_PATH, QRELS_PATH, MANIFEST_PATH]):
        return False, ["thiếu file trong data/processed/"]
    m = read_json(MANIFEST_PATH)
    reasons = []
    if m.get("run_mode") != RUN_MODE:
        reasons.append("RUN_MODE khác")
    if RUN_MODE == "smoke" and (m.get("smoke") or {}).get("params") != SMOKE_PARAMS:
        reasons.append("tham số smoke khác")
    if m["source"]["repos"] != download_meta["repos"]:
        reasons.append("revision dữ liệu nguồn khác")
    if pq.ParquetFile(CORPUS_PATH).metadata.num_rows != m["counts"]["corpus_docs"]:
        reasons.append("số dòng corpus khác")
    elif corpus_fingerprint_from_parquet(CORPUS_PATH)[0] != m["fingerprints"]["corpus_fingerprint"]:
        reasons.append("corpus_fingerprint khác")
    q_file, qr_file = read_tsv(QUERIES_PATH), read_tsv(QRELS_PATH)
    if len(q_file) != m["counts"]["queries"] or query_fingerprint(q_file) != m["fingerprints"]["query_fingerprint"]:
        reasons.append("queries.tsv khác manifest")
    if len(qr_file) != m["counts"]["qrels_rows"] or qrels_fingerprint(qr_file) != m["fingerprints"]["qrels_fingerprint"]:
        reasons.append("qrels.tsv khác manifest")
    if query_fingerprint(q_file) != query_fingerprint(queries):
        reasons.append("queries tính lại từ data/raw khác file đã lưu")
    return not reasons, reasons


valid, reasons = processed_is_valid()
SKIP_REBUILD = valid and not FORCE_REBUILD
if SKIP_REBUILD:
    print("✅ data/processed/ đã hợp lệ → bỏ qua xử lý (đặt FORCE_REBUILD=True để tạo lại).")
else:
    print("Sẽ tạo lại data/processed/.", "Lý do:", "FORCE_REBUILD=True" if valid else "; ".join(reasons))
'''),
        md('''
        ## 6. Xử lý corpus → `corpus.parquet`
        Đọc parquet gốc theo batch (không nạp cả 4,6 triệu dòng một lúc), giữ `title`, `text` gốc và tạo
        `search_text = title + ". " + text` (nếu title rỗng thì `search_text = text`). Giá trị null → chuỗi rỗng.
        Nếu có `entity_id` trùng thì giữ lần xuất hiện đầu tiên (số lượng ghi vào báo cáo).
        '''),
        code(r'''
CORPUS_SCHEMA = pa.schema([("entity_id", pa.string()), ("title", pa.string()),
                           ("text", pa.string()), ("search_text", pa.string())])

if not SKIP_REBUILD:
    if MANIFEST_PATH.exists():
        MANIFEST_PATH.unlink()  # manifest chỉ được ghi lại khi mọi file đã xong
    total_rows = sum(pq.ParquetFile(RAW_DIR / f["local_path"]).metadata.num_rows for f in corpus_files)
    if RUN_MODE == "smoke":
        needed_ids = pa.array(sorted(set(qrels["entity_id"])), type=pa.string())
        extra_pos = np.sort(np.random.default_rng(SEED + 1).choice(
            total_rows, size=min(SMOKE_N_EXTRA_DOCS, total_rows), replace=False))
    stats = {"raw_rows": 0, "written": 0, "duplicate_ids_dropped": 0,
             "empty_title": 0, "empty_text": 0, "empty_title_and_text": 0}
    seen_ids = set()
    tmp_path = CORPUS_PATH.with_name("corpus.parquet.tmp")
    writer = pq.ParquetWriter(tmp_path, CORPUS_SCHEMA, compression="zstd")
    offset, t0 = 0, time.time()
    pbar = tqdm(total=total_rows, unit="doc", desc="corpus")
    for f in corpus_files:
        for batch in pq.ParquetFile(RAW_DIR / f["local_path"]).iter_batches(
                batch_size=CORPUS_BATCH_SIZE, columns=["_id", "title", "text"]):
            n = batch.num_rows
            ids = pc.cast(batch.column("_id"), pa.string())
            title = pc.fill_null(pc.cast(batch.column("title"), pa.string()), "")
            text = pc.fill_null(pc.cast(batch.column("text"), pa.string()), "")
            if RUN_MODE == "smoke":
                lo, hi = np.searchsorted(extra_pos, [offset, offset + n])
                pos_mask = np.zeros(n, dtype=bool)
                pos_mask[extra_pos[lo:hi] - offset] = True
                mask = pc.or_(pc.is_in(ids, value_set=needed_ids), pa.array(pos_mask))
                ids, title, text = ids.filter(mask), title.filter(mask), text.filter(mask)
            keep = np.ones(len(ids), dtype=bool)
            for i, eid in enumerate(ids.to_pylist()):
                if eid in seen_ids:
                    keep[i] = False
                else:
                    seen_ids.add(eid)
            if not keep.all():
                stats["duplicate_ids_dropped"] += int((~keep).sum())
                keep_arr = pa.array(keep)
                ids, title, text = ids.filter(keep_arr), title.filter(keep_arr), text.filter(keep_arr)
            title_empty = pc.equal(pc.utf8_trim_whitespace(title), "")
            text_empty = pc.equal(pc.utf8_trim_whitespace(text), "")
            stats["empty_title"] += pc.sum(title_empty).as_py() or 0
            stats["empty_text"] += pc.sum(text_empty).as_py() or 0
            stats["empty_title_and_text"] += pc.sum(pc.and_(title_empty, text_empty)).as_py() or 0
            search_text = pc.if_else(title_empty, text, pc.binary_join_element_wise(title, text, ". "))
            writer.write_table(pa.Table.from_arrays([ids, title, text, search_text], schema=CORPUS_SCHEMA),
                               row_group_size=100_000)
            stats["raw_rows"] += n
            stats["written"] += len(ids)
            offset += n
            pbar.update(n)
    pbar.close()
    writer.close()
    os.replace(tmp_path, CORPUS_PATH)
    corpus_fp = sha256_of_strings(seen_ids)
    print(f"Đã ghi {stats['written']:,}/{stats['raw_rows']:,} tài liệu vào {CORPUS_PATH} ({time.time() - t0:.0f}s)")
else:
    corpus_fp, _ids = corpus_fingerprint_from_parquet(CORPUS_PATH)
    seen_ids = set(_ids)
    del _ids
'''),
        md('''
        ## 7. Báo cáo chất lượng dữ liệu
        Số tài liệu, số truy vấn theo split, số qrels theo mức relevance, ID trùng, trường rỗng,
        qrels trỏ tới entity không có trong corpus.
        '''),
        code(r'''
qrels_missing_entity = qrels[~qrels["entity_id"].isin(seen_ids)]
rel_table = pd.crosstab(qrels["split"], qrels["relevance"], margins=True, margins_name="tổng")
if not SKIP_REBUILD:
    quality_report = {
        "corpus_docs": len(seen_ids),
        "corpus_raw_rows_scanned": stats["raw_rows"],
        "corpus_duplicate_ids_dropped": stats["duplicate_ids_dropped"],
        "corpus_empty_title": stats["empty_title"],
        "corpus_empty_text": stats["empty_text"],
        "corpus_empty_title_and_text": stats["empty_title_and_text"],
        "queries_raw": len(q_raw),
        "queries_used": len(queries),
        "queries_per_split": queries["split"].value_counts().sort_index().to_dict(),
        "queries_without_qrels_dropped": len(queries_without_qrels),
        "queries_duplicate_ids": n_dup_query_ids,
        "queries_whitespace_fixed": n_query_ws_fixed,
        "qrels_rows": len(qrels),
        "qrels_duplicate_rows": int(qrels.duplicated(["query_id", "entity_id", "split"]).sum()),
        "qrels_per_split_relevance": {s: {str(k): int(v) for k, v in g["relevance"].value_counts().sort_index().items()}
                                      for s, g in qrels.groupby("split")},
        "qrels_queries_without_text": len(set(qrels["query_id"]) - set(queries["query_id"])),
        "qrels_entities_missing_in_corpus_rows": len(qrels_missing_entity),
        "qrels_entities_missing_in_corpus_unique": int(qrels_missing_entity["entity_id"].nunique()),
        "qrels_entities_missing_in_corpus_relevant_rows": int((qrels_missing_entity["relevance"] >= 1).sum()),
    }
else:
    quality_report = read_json(MANIFEST_PATH)["quality_report"]

print("Số qrels theo split × relevance:")
display(rel_table)
print(pd.Series(quality_report).to_string())
if quality_report["qrels_entities_missing_in_corpus_rows"]:
    print("\nVí dụ qrels trỏ tới entity không có trong corpus:")
    display(qrels_missing_entity.head())
'''),
        md('''
        ## 8. Ghi `queries.tsv`, `qrels.tsv` và `manifest.json`
        Fingerprint: `corpus_fingerprint` = sha256 của danh sách `entity_id` đã sắp xếp;
        `query_fingerprint` = sha256 của các dòng `query_id\\tquery_text\\tsplit` đã sắp xếp; tương tự cho qrels.
        Manifest được ghi **cuối cùng** để đánh dấu dữ liệu đã hoàn chỉnh.
        '''),
        code(r'''
if not SKIP_REBUILD:
    write_tsv(queries[["query_id", "query_text", "split"]], QUERIES_PATH)
    write_tsv(qrels[["query_id", "entity_id", "relevance", "split"]], QRELS_PATH)
    manifest = {
        "created_at": now_iso(),
        "run_mode": RUN_MODE,
        "smoke": {"params": SMOKE_PARAMS, "selected_query_ids": queries["query_id"].tolist()} if RUN_MODE == "smoke" else None,
        "source": {
            "repos": download_meta["repos"],
            "files": download_meta["files"],
            "downloaded_at": download_meta["downloaded_at"],
            "raw_metadata": raw_metadata,
            "qrels_split_names": QRELS_SPLIT_NAMES,
        },
        "splits": sorted(queries["split"].unique()),
        "counts": {
            "corpus_docs": len(seen_ids),
            "queries": len(queries),
            "queries_per_split": queries["split"].value_counts().sort_index().to_dict(),
            "qrels_rows": len(qrels),
        },
        "schema": {
            "corpus.parquet": ["entity_id", "title", "text", "search_text"],
            "queries.tsv": ["query_id", "query_text", "split"],
            "qrels.tsv": ["query_id", "entity_id", "relevance", "split"],
        },
        "preprocessing": {
            "search_text": "title + '. ' + text; nếu title rỗng thì chỉ dùng text",
            "nulls": "null → chuỗi rỗng",
            "duplicate_entity_ids": "giữ lần xuất hiện đầu tiên",
            "query_text": "thay tab/xuống dòng bằng khoảng trắng",
            "queries_without_qrels": "không đưa vào queries.tsv",
            "qrels": "giữ nguyên mọi dòng, kể cả relevance = 0",
            "corpus_batch_size": CORPUS_BATCH_SIZE,
        },
        "fingerprints": {
            "corpus_fingerprint": corpus_fp,
            "query_fingerprint": query_fingerprint(queries),
            "qrels_fingerprint": qrels_fingerprint(qrels.astype({"relevance": str})),
            "method": "sha256 của các chuỗi đã sắp xếp, mỗi chuỗi kết thúc bằng '\\n'",
        },
        "quality_report": quality_report,
        "library_versions": lib_versions(["pandas", "pyarrow", "numpy", "huggingface_hub"]),
        "runtime": runtime_info(),
    }
    write_json(manifest, MANIFEST_PATH)
    print("Đã ghi", QUERIES_PATH.name, QRELS_PATH.name, MANIFEST_PATH.name)

# Kiểm tra lại từ ổ đĩa
valid, reasons = processed_is_valid()
assert valid, reasons
manifest = read_json(MANIFEST_PATH)
print("✅ data/processed/ hợp lệ.")
print(json.dumps({k: manifest[k] for k in ["run_mode", "counts", "fingerprints"]}, ensure_ascii=False, indent=2))
'''),
        md('''
        ## Tóm tắt
        - `data/processed/` (hoặc `_smoke/data/processed/`) đã sẵn sàng cho notebook 02 (BM25) và 03 (Dense); hai notebook này chạy độc lập, có thể chạy song song trên hai máy.
        - Số truy vấn theo split, số qrels theo mức relevance và các vấn đề dữ liệu được in ở trên và lưu trong `manifest.json`.
        '''),
    ]
    return nb(cells)


# ---------------------------------------------------------------------------
# 02 — BM25
# ---------------------------------------------------------------------------

def build_02():
    cells = [
        md('''
        # 02 · BM25 baseline (bm25s + PyStemmer)

        **Mục tiêu:** xây chỉ mục BM25 cho toàn bộ corpus, truy hồi top 100 cho mọi truy vấn, đo latency từng truy vấn.

        | | |
        |---|---|
        | **Đầu vào** | `data/processed/{corpus.parquet, queries.tsv, manifest.json}` (từ notebook 01) |
        | **Đầu ra** | `artifacts/bm25_index/` · `results/bm25/{run.tsv, latency.tsv, run_meta.json}` |
        | **Chạy trước** | `01_data_preparation.ipynb` (cùng `RUN_MODE`) |
        | **Runtime Colab** | CPU, nên chọn High-RAM nếu có |
        | **Thời gian ước tính** | smoke: 1–3 phút · full: ~30–90 phút để build index (lần đầu), truy hồi vài phút |

        Thư viện: [bm25s](https://github.com/xhluca/bm25s) (BM25 sparse, lưu/nạp bằng mmap),
        [PyStemmer](https://github.com/snowballstem/pystemmer) (Snowball stemmer tiếng Anh).
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD + '''
K1 = 0.9                      # tham số BM25 k1
B = 0.4                       # tham số BM25 b
TOP_K = 100                   # số kết quả mỗi truy vấn
N_WARMUP = 5                  # số truy vấn warm-up (không tính latency)
STOPWORDS = "en"              # stopwords tiếng Anh của bm25s
STEMMER_LANGUAGE = "english"  # Snowball stemmer
TOKENIZE_BATCH_SIZE = 100_000 # số tài liệu đọc mỗi lần khi tokenize
RAM_WARNING_FRACTION = 0.85   # cảnh báo nếu RAM hệ thống dùng vượt ngưỡng này
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code(["bm25s==0.3.17", "PyStemmer==3.2.1"]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + LATENCY_HELPER + r'''

import array, threading
import psutil
import bm25s
import Stemmer

LIBS = ["bm25s", "PyStemmer", "numpy", "pandas", "pyarrow", "psutil"]
print(lib_versions(LIBS))


class PeakMemoryMonitor:
    """Lấy mẫu RSS của tiến trình ở luồng nền để ghi RAM đỉnh."""

    def __init__(self, interval=0.2):
        self.interval, self.peak = interval, 0
        self._stop = threading.Event()
        self._proc = psutil.Process()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)


def check_ram(stage):
    vm = psutil.virtual_memory()
    print(f"[{stage}] RAM hệ thống: dùng {vm.percent:.0f}% ({vm.used / 1e9:.1f}/{vm.total / 1e9:.1f} GB), "
          f"tiến trình: {psutil.Process().memory_info().rss / 1e9:.2f} GB")
    if vm.percent / 100 > RAM_WARNING_FRACTION:
        print("⚠️ RAM gần hết. Nếu Colab bị crash ở bước này, xem mục 'Phương án dự phòng: Pyserini' cuối notebook.")
'''),
        md('''
        ## 1. Đọc dữ liệu và kiểm tra fingerprint
        Tính lại fingerprint của `corpus.parquet` và `queries.tsv`, so với `manifest.json` của notebook 01.
        '''),
        code(CHECK_INPUTS_CODE),
        md('''
        ## 2. Xây hoặc nạp chỉ mục BM25
        - Tokenizer của bm25s: chữ thường, tách từ theo regex `\\w\\w+`, bỏ stopwords tiếng Anh, Snowball stemming.
        - Đọc `search_text` theo batch, chuyển token id của mỗi tài liệu sang `array('i')` (4 byte/token) và bỏ text ngay để tiết kiệm RAM.
        - Lưu chỉ mục + vocab vào `artifacts/bm25_index/`; lần sau nạp lại bằng mmap, không build lại (trừ khi `FORCE_REBUILD=True`).
        - Ghi RAM đỉnh của tiến trình trong lúc build vào `bm25_meta.json` và `run_meta.json`.
        '''),
        code(r'''
BM25_META_PATH = BM25_INDEX_DIR / "bm25_meta.json"
BM25_IDS_PATH = BM25_INDEX_DIR / "entity_ids.npy"
INDEX_PARAMS = {"k1": K1, "b": B, "stopwords": STOPWORDS, "stemmer": f"PyStemmer:{STEMMER_LANGUAGE}",
                "tokenizer": "bm25s.tokenization.Tokenizer(lower=True, splitter=r'(?u)\\b\\w\\w+\\b')"}


def bm25_index_is_valid():
    if not (BM25_META_PATH.exists() and BM25_IDS_PATH.exists()):
        return False
    m = read_json(BM25_META_PATH)
    return (m.get("corpus_fingerprint") == corpus_fp and m.get("params") == INDEX_PARAMS
            and m.get("n_docs") == N_DOCS)


stemmer = Stemmer.Stemmer(STEMMER_LANGUAGE)
check_ram("trước khi build/nạp")
if bm25_index_is_valid() and not FORCE_REBUILD:
    t0 = time.time()
    retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), mmap=True)
    tokenizer = bm25s.tokenization.Tokenizer(stopwords=STOPWORDS, stemmer=stemmer)
    tokenizer.load_vocab(str(BM25_INDEX_DIR))
    tokenizer.load_stopwords(str(BM25_INDEX_DIR))
    index_entity_ids = np.load(BM25_IDS_PATH, allow_pickle=True)
    bm25_meta = read_json(BM25_META_PATH)
    index_built_now = False
    print(f"✅ Nạp chỉ mục BM25 có sẵn (mmap) trong {time.time() - t0:.1f}s")
else:
    for p in BM25_INDEX_DIR.glob("*"):
        if p.is_file():
            p.unlink()
    tokenizer = bm25s.tokenization.Tokenizer(stopwords=STOPWORDS, stemmer=stemmer)
    t_build = time.time()
    with PeakMemoryMonitor() as mem:
        corpus_token_ids, index_entity_ids = [], []
        pf = pq.ParquetFile(CORPUS_PATH)
        pbar = tqdm(total=N_DOCS, unit="doc", desc="tokenize")
        for batch in pf.iter_batches(batch_size=TOKENIZE_BATCH_SIZE, columns=["entity_id", "search_text"]):
            texts = batch.column("search_text").to_pylist()
            index_entity_ids.extend(batch.column("entity_id").to_pylist())
            for token_ids in tokenizer.streaming_tokenize(texts):
                corpus_token_ids.append(array.array("i", token_ids))
            pbar.update(len(texts))
            del texts
        pbar.close()
        t_tok = time.time() - t_build
        check_ram("sau tokenize")
        retriever = bm25s.BM25(k1=K1, b=B)
        retriever.index((corpus_token_ids, tokenizer.get_vocab_dict()), show_progress=True)
        del corpus_token_ids
        gc.collect()
        check_ram("sau index")
    build_seconds = time.time() - t_build
    retriever.save(str(BM25_INDEX_DIR))
    tokenizer.save_vocab(str(BM25_INDEX_DIR))
    tokenizer.save_stopwords(str(BM25_INDEX_DIR))
    index_entity_ids = np.array(index_entity_ids, dtype=object)
    np.save(BM25_IDS_PATH, index_entity_ids, allow_pickle=True)
    bm25_meta = {
        "created_at": now_iso(), "params": INDEX_PARAMS, "n_docs": N_DOCS, "corpus_fingerprint": corpus_fp,
        "vocab_size": len(retriever.vocab_dict), "tokenize_seconds": round(t_tok, 1),
        "build_seconds": round(build_seconds, 1), "peak_rss_gb_build": round(mem.peak / 1e9, 3),
        "system_ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "library_versions": lib_versions(LIBS),
    }
    write_json(bm25_meta, BM25_META_PATH)
    index_built_now = True
    print(f"✅ Build xong trong {build_seconds / 60:.1f} phút, RAM đỉnh {mem.peak / 1e9:.2f} GB, vocab {len(retriever.vocab_dict):,}")

if len(index_entity_ids) != N_DOCS:
    raise RuntimeError("Số tài liệu trong chỉ mục BM25 khác corpus. Chạy lại với FORCE_REBUILD=True.")
'''),
        md('''
        ## 3. Truy hồi top 100 và đo latency
        Mỗi truy vấn chạy riêng (batch = 1) sau khi chỉ mục đã nạp; warm-up `N_WARMUP` truy vấn đầu, không tính.
        Latency gồm tokenize truy vấn + chấm điểm + chọn top-k. Chỉ giữ tài liệu có điểm BM25 > 0
        (tài liệu điểm 0 không khớp từ nào, thứ tự giữa chúng là tùy ý); hòa điểm thì xếp theo `entity_id`.
        Truy vấn không còn token nào sau tokenize (toàn stopword/từ lạ) cho kết quả rỗng.
        '''),
        code(r'''
EMPTY_TOKEN_ID = tokenizer.get_vocab_dict().get("")
k = min(TOP_K, N_DOCS)


def bm25_search(qid, text):
    q_ids = tokenizer.tokenize([text], update_vocab=False, return_as="ids", show_progress=False)[0]
    q_ids = [i for i in q_ids if i != EMPTY_TOKEN_ID]
    if not q_ids:
        return []
    docs, scores = retriever.retrieve([q_ids], k=k, show_progress=False)
    hits = [(index_entity_ids[d], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
    return sorted(hits, key=lambda h: (-h[1], h[0]))


query_items = list(zip(queries["query_id"], queries["query_text"]))
hits_by_query, latencies = measure_per_query(query_items, bm25_search, N_WARMUP, desc="BM25")
depths = pd.Series({q: len(h) for q, h in hits_by_query.items()})
print(f"Truy vấn: {len(depths)} | không có kết quả: {(depths == 0).sum()} | độ sâu < {TOP_K}: {(depths < TOP_K).sum()}")
print(f"Latency: mean {np.mean(list(latencies.values())) * 1000:.1f} ms, median {np.median(list(latencies.values())) * 1000:.1f} ms")
'''),
        md('## 4. Lưu `run.tsv`, `latency.tsv`, `run_meta.json`'),
        code(r'''
DEVICE = "cpu"
run_df = hits_to_run_df(hits_by_query, "bm25")
write_tsv(run_df, BM25_RESULTS_DIR / "run.tsv")
write_tsv(latency_df(latencies, "bm25", DEVICE), BM25_RESULTS_DIR / "latency.tsv")
run_meta = {
    "method": "bm25",
    "backend": "bm25s",
    "params": INDEX_PARAMS,
    "top_k": TOP_K,
    "model": None,
    "corpus_fingerprint": corpus_fp,
    "query_fingerprint": query_fp,
    "n_queries": len(queries),
    "n_queries_without_results": int((depths == 0).sum()),
    "queries_without_results": sorted(depths[depths == 0].index),
    "n_queries_depth_lt_top_k": int((depths < TOP_K).sum()),
    "result_filter": "chỉ giữ tài liệu có điểm BM25 > 0; hòa điểm xếp theo entity_id",
    "index": {"dir": str(BM25_INDEX_DIR), "built_now": index_built_now, "loaded_with_mmap": not index_built_now,
              **{k_: bm25_meta.get(k_) for k_ in ["build_seconds", "tokenize_seconds", "peak_rss_gb_build", "vocab_size", "system_ram_gb"]}},
    "latency": {"batch_size": 1, "n_warmup": N_WARMUP, "timer": "time.perf_counter",
                "includes": "tokenize truy vấn + chấm điểm + top-k", "excludes": "nạp chỉ mục"},
    "device": DEVICE,
    "runtime": runtime_info(),
    "created_at": now_iso(),
    "run_mode": RUN_MODE,
    "library_versions": lib_versions(LIBS),
}
write_json(run_meta, BM25_RESULTS_DIR / "run_meta.json")
print("Đã ghi vào", BM25_RESULTS_DIR)
display(run_df.head(10))
'''),
        md('''
        ## Phương án dự phòng: Pyserini (Lucene)
        Nếu Colab hết RAM ở bước build (kernel restart, hoặc cảnh báo RAM ở trên), dùng Pyserini — chỉ mục Lucene nằm trên đĩa nên tốn ít RAM:
        1. Cài Java 21 và Pyserini: `!apt-get install -y openjdk-21-jdk-headless` rồi `!pip install pyserini`.
        2. Xuất `corpus.parquet` thành JSONL (`{"id": entity_id, "contents": search_text}`), build bằng
           `python -m pyserini.index.lucene --collection JsonCollection --input <thư mục jsonl> --index artifacts/bm25_index/lucene --generator DefaultLuceneDocumentGenerator --threads 2 --storeRaw`.
        3. Truy hồi bằng `LuceneSearcher(...)`, `searcher.set_bm25(k1=0.9, b=0.4)`, `searcher.search(q, k=100)`; ghi `run.tsv`/`latency.tsv` cùng định dạng, `run_meta.json` ghi `"backend": "pyserini"` và lý do chuyển.

        Lưu ý: tokenizer/stemmer của Lucene (Porter) khác bm25s nên điểm số không giống hệt. Phần này chưa được kiểm thử trong notebook.
        '''),
    ]
    return nb(cells)


# ---------------------------------------------------------------------------
# 03 — Dense retrieval
# ---------------------------------------------------------------------------

def build_03():
    cells = [
        md('''
        # 03 · Dense retrieval (Sentence-Transformers + FAISS)

        **Mục tiêu:** encode toàn bộ corpus bằng bi-encoder, xây chỉ mục FAISS inner product, truy hồi top 100 cho mọi truy vấn, đo latency.

        | | |
        |---|---|
        | **Đầu vào** | `data/processed/{corpus.parquet, queries.tsv, manifest.json}` (từ notebook 01) |
        | **Đầu ra** | `artifacts/dense_index/{chunks/, index.faiss, entity_ids.npy, index_meta.json}` · `results/dense/{run.tsv, latency.tsv, run_meta.json}` |
        | **Chạy trước** | `01_data_preparation.ipynb` (cùng `RUN_MODE`) |
        | **Runtime Colab** | **GPU (T4)** |
        | **Thời gian ước tính** | smoke: 2–5 phút (CPU) · full: ~1–2 giờ encode trên T4 (notebook in ETA thực tế), có thể dừng giữa chừng và chạy tiếp |

        Model: [`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) (384 chiều, huấn luyện cho tìm kiếm, dùng cosine).
        Thư viện: [sentence-transformers](https://www.sbert.net), [FAISS](https://github.com/facebookresearch/faiss).
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD + '''
MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
MAX_SEQ_LENGTH = 256          # số token tối đa của mỗi tài liệu khi encode
ENCODE_BATCH_SIZE = 256       # batch khi encode corpus (giảm nếu GPU hết bộ nhớ)
USE_FP16_ON_GPU = True        # encode bằng fp16 trên GPU
CHUNK_SIZE_FULL = 100_000     # số tài liệu mỗi chunk checkpoint (full)
CHUNK_SIZE_SMOKE = 5_000      # smoke: chunk nhỏ để kiểm tra cơ chế resume
INDEX_TYPE = "sq_fp16"        # "sq_fp16" = IndexScalarQuantizer(QT_fp16) ~3,5 GB; "flat_ip" = IndexFlatIP ~7 GB
TOP_K = 100                   # số kết quả mỗi truy vấn
N_WARMUP = 5                  # số truy vấn warm-up (không tính latency)
LOCAL_CACHE_DIR = "/content/dense_cache"  # Colab: copy index.faiss về đây trước khi nạp (đọc từ Drive rất chậm)
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code(["faiss-cpu==1.16.1"]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + LATENCY_HELPER + r'''

import torch
import faiss
from sentence_transformers import SentenceTransformer

LIBS = ["sentence-transformers", "transformers", "torch", "faiss-cpu", "numpy", "pandas", "pyarrow"]
print(lib_versions(LIBS))
ENCODE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if ENCODE_DEVICE == "cuda" else None
CHUNK_SIZE = CHUNK_SIZE_FULL if RUN_MODE == "full" else CHUNK_SIZE_SMOKE
print("Thiết bị encode:", ENCODE_DEVICE, GPU_NAME or "")
if ENCODE_DEVICE == "cpu":
    print("⚠️ Không có GPU: encode 4,6 triệu tài liệu trên CPU có thể mất nhiều giờ đến hàng chục giờ. "
          "Trên Colab chọn Runtime → Change runtime type → T4 GPU. ETA thực tế được in sau chunk đầu tiên.")
'''),
        md('## 1. Đọc dữ liệu và kiểm tra fingerprint'),
        code(CHECK_INPUTS_CODE + r'''
corpus_order_fp = sha256_of_strings(corpus_ids, sort=False)  # thứ tự dòng, dùng để khớp chunk ↔ entity_id
'''),
        md('''
        ## 2. Nạp model
        Embedding được chuẩn hóa L2 nên inner product = cosine. Trên GPU dùng fp16.
        '''),
        code(r'''
model = SentenceTransformer(MODEL_NAME, device=ENCODE_DEVICE)
model.max_seq_length = MAX_SEQ_LENGTH
if ENCODE_DEVICE == "cuda" and USE_FP16_ON_GPU:
    model.half()
EMB_DIM = model.encode(["probe"], normalize_embeddings=True, convert_to_numpy=True).shape[1]
print(f"{MODEL_NAME}: dim={EMB_DIM}, max_seq_length={model.max_seq_length}, fp16={ENCODE_DEVICE == 'cuda' and USE_FP16_ON_GPU}")
'''),
        md('''
        ## 3. Encode corpus theo chunk (có resume)
        - Chunk `i` chứa các dòng `[i·CHUNK_SIZE, (i+1)·CHUNK_SIZE)` của `corpus.parquet`, lưu ngay thành
          `chunks/chunk_XXXXX.npy` (float16) trên Drive. Ghi qua file tạm rồi đổi tên nên chunk dở dang không bị coi là xong.
        - Chạy lại: chunk đã có và đúng kích thước được bỏ qua → tiếp tục được sau khi Colab ngắt.
        - `chunks/chunks_meta.json` ghi model, `max_seq_length`, `CHUNK_SIZE`, fingerprint (cả thứ tự dòng). Nếu khác cấu hình hiện tại thì dừng, trừ khi `FORCE_REBUILD=True` (xóa chunk cũ).
        '''),
        code(r'''
CHUNKS_DIR = DENSE_INDEX_DIR / "chunks"
CHUNKS_META_PATH = CHUNKS_DIR / "chunks_meta.json"
CHUNKS_PROGRESS_PATH = CHUNKS_DIR / "progress.json"
N_CHUNKS = (N_DOCS + CHUNK_SIZE - 1) // CHUNK_SIZE
chunks_meta = {"model": MODEL_NAME, "max_seq_length": MAX_SEQ_LENGTH, "dim": int(EMB_DIM), "dtype": "float16",
               "normalized": True, "chunk_size": CHUNK_SIZE, "n_chunks": N_CHUNKS, "n_docs": N_DOCS,
               "corpus_fingerprint": corpus_fp, "corpus_order_fingerprint": corpus_order_fp}

if FORCE_REBUILD:
    shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
    for name in ["index.faiss", "entity_ids.npy", "index_meta.json"]:
        (DENSE_INDEX_DIR / name).unlink(missing_ok=True)
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
if CHUNKS_META_PATH.exists():
    old = read_json(CHUNKS_META_PATH)
    if old != chunks_meta:
        diff = {k_: (old.get(k_), v) for k_, v in chunks_meta.items() if old.get(k_) != v}
        raise RuntimeError(f"Chunk cũ trong {CHUNKS_DIR} khác cấu hình hiện tại: {diff}\n"
                           "→ Đặt FORCE_REBUILD=True để xóa và encode lại.")
else:
    write_json(chunks_meta, CHUNKS_META_PATH)
progress = read_json(CHUNKS_PROGRESS_PATH) if CHUNKS_PROGRESS_PATH.exists() else {}


def chunk_path(i):
    return CHUNKS_DIR / f"chunk_{i:05d}.npy"


def chunk_is_done(i, n_rows):
    p = chunk_path(i)
    if not p.exists():
        return False
    try:
        arr = np.load(p, mmap_mode="r")
        return arr.shape == (n_rows, EMB_DIM) and arr.dtype == np.float16
    except Exception:
        return False


def iter_corpus_chunks():
    pf = pq.ParquetFile(CORPUS_PATH)
    buf = []
    for batch in pf.iter_batches(batch_size=min(CHUNK_SIZE, 50_000), columns=["search_text"]):
        buf.extend(batch.column("search_text").to_pylist())
        while len(buf) >= CHUNK_SIZE:
            yield buf[:CHUNK_SIZE]
            buf = buf[CHUNK_SIZE:]
    if buf:
        yield buf


n_done_before = sum(chunk_is_done(i, min(CHUNK_SIZE, N_DOCS - i * CHUNK_SIZE)) for i in range(N_CHUNKS))
print(f"{N_CHUNKS} chunk × {CHUNK_SIZE:,} tài liệu; đã có {n_done_before} chunk từ lần chạy trước.")
encoded_docs, encode_seconds = 0, 0.0
for i, texts in enumerate(tqdm(iter_corpus_chunks(), total=N_CHUNKS, desc="chunks")):
    if chunk_is_done(i, len(texts)):
        continue
    t0 = time.time()
    emb = model.encode(texts, batch_size=ENCODE_BATCH_SIZE, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    tmp = chunk_path(i).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, emb)
    os.replace(tmp, chunk_path(i))
    dt = time.time() - t0
    encoded_docs += len(texts)
    encode_seconds += dt
    progress[str(i)] = {"n_docs": len(texts), "seconds": round(dt, 2), "device": ENCODE_DEVICE, "gpu": GPU_NAME,
                        "finished_at": now_iso()}
    write_json(progress, CHUNKS_PROGRESS_PATH)
    rate = encoded_docs / encode_seconds
    remaining = N_DOCS - (i + 1) * CHUNK_SIZE
    print(f"chunk {i:05d}: {len(texts):,} docs trong {dt:.0f}s ({rate:,.0f} docs/s) | "
          f"ETA phần còn lại ≈ {max(remaining, 0) / rate / 60:.0f} phút | ước tính 4,6M docs ≈ {4.6e6 / rate / 3600:.1f} giờ")

missing = [i for i in range(N_CHUNKS) if not chunk_is_done(i, min(CHUNK_SIZE, N_DOCS - i * CHUNK_SIZE))]
if missing:
    raise RuntimeError(f"Còn {len(missing)} chunk chưa encode: {missing[:10]} … Chạy lại ô này.")
total_encode_seconds = sum(v["seconds"] for v in progress.values())
print(f"✅ Đủ {N_CHUNKS} chunk. Tổng thời gian encode đã ghi: {total_encode_seconds / 60:.1f} phút")
'''),
        md('''
        ## 4. Xây hoặc nạp chỉ mục FAISS
        - `sq_fp16`: `IndexScalarQuantizer(dim, QT_fp16, METRIC_INNER_PRODUCT)` — lưu vector dạng fp16, tìm kiếm chính xác (brute force), ~3,5 GB cho 4,6M vector.
        - `flat_ip`: `IndexFlatIP` — float32, ~7 GB.
        - Kiểm tra số vector = số tài liệu. Lưu `index.faiss`, `entity_ids.npy` (vị trí → `entity_id`, mảng object, nạp với `allow_pickle=True`), `index_meta.json`.
        - Trên Colab, copy `index.faiss` từ Drive về `LOCAL_CACHE_DIR` rồi mới nạp.
        '''),
        code(r'''
INDEX_PATH = DENSE_INDEX_DIR / "index.faiss"
IDS_PATH = DENSE_INDEX_DIR / "entity_ids.npy"
INDEX_META_PATH = DENSE_INDEX_DIR / "index_meta.json"
INDEX_SPEC = {"model": MODEL_NAME, "max_seq_length": MAX_SEQ_LENGTH, "dim": int(EMB_DIM), "metric": "inner_product",
              "index_type": INDEX_TYPE, "corpus_fingerprint": corpus_fp, "corpus_order_fingerprint": corpus_order_fp,
              "n_vectors": N_DOCS}


def make_index(dim):
    if INDEX_TYPE == "sq_fp16":
        return faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    if INDEX_TYPE == "flat_ip":
        return faiss.IndexFlatIP(dim)
    raise ValueError('INDEX_TYPE phải là "sq_fp16" hoặc "flat_ip"')


def dense_index_is_valid():
    if not (INDEX_PATH.exists() and IDS_PATH.exists() and INDEX_META_PATH.exists()):
        return False
    m = read_json(INDEX_META_PATH)
    return all(m.get(k_) == v for k_, v in INDEX_SPEC.items())


if dense_index_is_valid() and not FORCE_REBUILD:
    load_path = INDEX_PATH
    if IN_COLAB:
        cache = Path(LOCAL_CACHE_DIR)
        cache.mkdir(parents=True, exist_ok=True)
        load_path = cache / "index.faiss"
        if not load_path.exists() or load_path.stat().st_size != INDEX_PATH.stat().st_size:
            t0 = time.time()
            shutil.copy(INDEX_PATH, load_path)
            print(f"Copy index.faiss Drive → {load_path} ({time.time() - t0:.0f}s)")
    t0 = time.time()
    index = faiss.read_index(str(load_path))
    index_entity_ids = np.load(IDS_PATH, allow_pickle=True)
    index_meta = read_json(INDEX_META_PATH)
    index_built_now = False
    print(f"✅ Nạp chỉ mục FAISS có sẵn ({index.ntotal:,} vector) trong {time.time() - t0:.1f}s")
else:
    t0 = time.time()
    index = make_index(EMB_DIM)
    for i in tqdm(range(N_CHUNKS), desc="faiss add"):
        index.add(np.load(chunk_path(i)).astype(np.float32))
    if index.ntotal != N_DOCS:
        raise RuntimeError(f"Số vector ({index.ntotal}) ≠ số tài liệu ({N_DOCS}).")
    tmp = INDEX_PATH.with_name("index.faiss.tmp")
    faiss.write_index(index, str(tmp))
    os.replace(tmp, INDEX_PATH)
    index_entity_ids = np.array(corpus_ids, dtype=object)
    with open(IDS_PATH.with_name("entity_ids.tmp"), "wb") as f:
        np.save(f, index_entity_ids, allow_pickle=True)
    os.replace(IDS_PATH.with_name("entity_ids.tmp"), IDS_PATH)
    index_meta = {**INDEX_SPEC, "faiss_class": type(index).__name__, "chunk_dtype": "float16",
                  "normalized": True, "chunk_size": CHUNK_SIZE, "n_chunks": N_CHUNKS,
                  "encode_seconds_total": round(total_encode_seconds, 1),
                  "encode_devices": sorted({f"{v['device']}:{v['gpu']}" for v in progress.values()}),
                  "build_seconds": round(time.time() - t0, 1), "index_file_bytes": INDEX_PATH.stat().st_size,
                  "created_at": now_iso(), "library_versions": lib_versions(LIBS)}
    write_json(index_meta, INDEX_META_PATH)
    index_built_now = True
    print(f"✅ Build chỉ mục {type(index).__name__} ({index.ntotal:,} vector) trong {time.time() - t0:.0f}s, "
          f"{INDEX_PATH.stat().st_size / 1e9:.2f} GB")

if index.ntotal != N_DOCS or len(index_entity_ids) != N_DOCS:
    raise RuntimeError("Số vector / entity_ids không khớp số tài liệu.")
'''),
        md('''
        ## 5. Truy hồi top 100 và đo latency
        Mỗi truy vấn chạy riêng (batch = 1): encode truy vấn (GPU nếu có) + tìm kiếm FAISS (CPU). Warm-up `N_WARMUP` truy vấn.
        Với GPU gọi `torch.cuda.synchronize()` trước khi dừng đồng hồ. Hòa điểm xếp theo `entity_id`.
        Cột `device` ghi rõ thiết bị cho từng phần, ví dụ `encode=cuda;search=cpu`.
        '''),
        code(r'''
k = min(TOP_K, N_DOCS)
DEVICE = f"encode={ENCODE_DEVICE};search=cpu"
sync_fn = torch.cuda.synchronize if ENCODE_DEVICE == "cuda" else None


def dense_search(qid, text):
    q = model.encode([text], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    scores, idx = index.search(q.astype(np.float32), k)
    hits = [(index_entity_ids[j], float(s)) for j, s in zip(idx[0], scores[0]) if j >= 0]
    return sorted(hits, key=lambda h: (-h[1], h[0]))


query_items = list(zip(queries["query_id"], queries["query_text"]))
hits_by_query, latencies = measure_per_query(query_items, dense_search, N_WARMUP, sync_fn=sync_fn, desc="Dense")
depths = pd.Series({q: len(h) for q, h in hits_by_query.items()})
print(f"Truy vấn: {len(depths)} | độ sâu < {TOP_K}: {(depths < TOP_K).sum()}")
print(f"Latency: mean {np.mean(list(latencies.values())) * 1000:.1f} ms, median {np.median(list(latencies.values())) * 1000:.1f} ms")
'''),
        md('## 6. Lưu `run.tsv`, `latency.tsv`, `run_meta.json`'),
        code(r'''
run_df = hits_to_run_df(hits_by_query, "dense")
write_tsv(run_df, DENSE_RESULTS_DIR / "run.tsv")
write_tsv(latency_df(latencies, "dense", DEVICE), DENSE_RESULTS_DIR / "latency.tsv")
run_meta = {
    "method": "dense",
    "model": MODEL_NAME,
    "params": {"max_seq_length": MAX_SEQ_LENGTH, "normalize_embeddings": True, "metric": "inner_product",
               "index_type": INDEX_TYPE, "faiss_class": type(index).__name__,
               "fp16_encode": ENCODE_DEVICE == "cuda" and USE_FP16_ON_GPU, "encode_batch_size": ENCODE_BATCH_SIZE,
               "chunk_size": CHUNK_SIZE},
    "top_k": TOP_K,
    "corpus_fingerprint": corpus_fp,
    "query_fingerprint": query_fp,
    "n_queries": len(queries),
    "n_queries_without_results": int((depths == 0).sum()),
    "queries_without_results": sorted(depths[depths == 0].index),
    "n_queries_depth_lt_top_k": int((depths < TOP_K).sum()),
    "index": {"dir": str(DENSE_INDEX_DIR), "built_now": index_built_now,
              **{k_: index_meta.get(k_) for k_ in ["encode_seconds_total", "encode_devices", "build_seconds", "index_file_bytes"]}},
    "latency": {"batch_size": 1, "n_warmup": N_WARMUP, "timer": "time.perf_counter", "cuda_synchronize": sync_fn is not None,
                "includes": "encode truy vấn + tìm kiếm FAISS + sắp xếp", "excludes": "nạp model và chỉ mục"},
    "device": DEVICE,
    "runtime": runtime_info(),
    "created_at": now_iso(),
    "run_mode": RUN_MODE,
    "library_versions": lib_versions(LIBS),
}
write_json(run_meta, DENSE_RESULTS_DIR / "run_meta.json")
print("Đã ghi vào", DENSE_RESULTS_DIR)
display(run_df.head(10))
'''),
    ]
    return nb(cells, gpu=True)


# ---------------------------------------------------------------------------
# 04 — Hybrid (RRF) + Cross-Encoder reranking
# ---------------------------------------------------------------------------

def build_04():
    cells = [
        md('''
        # 04 · Hybrid retrieval (RRF) + Cross-Encoder reranking

        **Mục tiêu:** hợp nhất run BM25 và Dense bằng Reciprocal Rank Fusion, sau đó xếp hạng lại top N bằng Cross-Encoder pretrained (không fine-tune). Đo latency riêng cho RRF và Cross-Encoder.

        | | |
        |---|---|
        | **Đầu vào** | `results/bm25/*`, `results/dense/*` (từ 02, 03) · `data/processed/{corpus.parquet, queries.tsv, manifest.json}` |
        | **Đầu ra** | `results/hybrid/{rrf_run.tsv, rrf_latency.tsv, ce_run.tsv, ce_latency.tsv, run_meta.json}` · cache model trong `artifacts/reranker/` |
        | **Chạy trước** | `01`, `02`, `03` (cùng `RUN_MODE`) |
        | **Runtime Colab** | **GPU (T4)** |
        | **Thời gian ước tính** | smoke: 1–3 phút (CPU) · full: ~5–15 phút trên T4 |

        RRF: [Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
        Cross-Encoder: [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) qua [sentence-transformers](https://www.sbert.net/docs/cross_encoder/usage/usage.html).
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD + '''
RRF_K = 60                    # hằng số k trong 1 / (k + rank)
TOP_K = 100                   # độ sâu run đầu ra
RERANK_TOP_N = 100            # số ứng viên RRF đầu tiên được Cross-Encoder chấm lại
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CE_MAX_LENGTH = 512           # số token tối đa của cặp (query, tài liệu)
CE_BATCH_SIZE = 100           # số cặp mỗi batch khi chấm một truy vấn
CE_USE_FP16_ON_GPU = False    # True = chạy Cross-Encoder fp16 trên GPU (nhanh hơn, chưa kiểm thử)
N_WARMUP = 5                  # số truy vấn warm-up (không tính latency)
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code([]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + LATENCY_HELPER + r'''

import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder

LIBS = ["sentence-transformers", "transformers", "torch", "huggingface_hub", "numpy", "pandas", "pyarrow"]
print(lib_versions(LIBS))
CE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Thiết bị Cross-Encoder:", CE_DEVICE, torch.cuda.get_device_name(0) if CE_DEVICE == "cuda" else "")
'''),
        md('''
        ## 1. Kiểm tra đầu vào
        Dừng với lỗi rõ ràng nếu thiếu file, run của 02/03 khác RUN_MODE, khác `corpus_fingerprint` / `query_fingerprint`
        với nhau hoặc với manifest hiện tại, hay không đủ truy vấn.
        '''),
        code(CHECK_INPUTS_CODE + r'''

SOURCES = {"bm25": (BM25_RESULTS_DIR, "02_bm25_baseline.ipynb"), "dense": (DENSE_RESULTS_DIR, "03_dense_retrieval.ipynb")}
runs, metas, errors = {}, {}, []
all_qids = set(queries["query_id"])
for name, (d, nb_name) in SOURCES.items():
    files = [d / "run.tsv", d / "latency.tsv", d / "run_meta.json"]
    if not all(p.exists() for p in files):
        errors.append(f"{name}: thiếu file trong {d} → chạy {nb_name} (RUN_MODE='{RUN_MODE}'), "
                      "hoặc copy nguyên thư mục kết quả từ Drive của người chạy vào đây.")
        continue
    meta = read_json(d / "run_meta.json")
    run = read_tsv(d / "run.tsv")
    lat = read_tsv(d / "latency.tsv")
    if meta.get("run_mode") != RUN_MODE:
        errors.append(f"{name}: run_meta.run_mode = {meta.get('run_mode')} ≠ {RUN_MODE}")
    if meta.get("corpus_fingerprint") != corpus_fp:
        errors.append(f"{name}: corpus_fingerprint khác manifest hiện tại → chạy lại {nb_name}")
    if meta.get("query_fingerprint") != query_fp:
        errors.append(f"{name}: query_fingerprint khác manifest hiện tại → chạy lại {nb_name}")
    if meta.get("n_queries") != len(queries) or set(lat["query_id"]) != all_qids:
        errors.append(f"{name}: không đủ {len(queries)} truy vấn (run_meta {meta.get('n_queries')}, latency {lat['query_id'].nunique()})")
    if not set(run["query_id"]) <= all_qids:
        errors.append(f"{name}: run chứa query_id không có trong queries.tsv")
    if list(run.columns) != ["query_id", "entity_id", "rank", "score", "method"]:
        errors.append(f"{name}: cột run.tsv sai: {list(run.columns)}")
    runs[name], metas[name] = run, meta
if not errors and metas["bm25"]["corpus_fingerprint"] != metas["dense"]["corpus_fingerprint"]:
    errors.append("BM25 và Dense dùng corpus khác nhau")
if errors:
    raise RuntimeError("Đầu vào chưa hợp lệ:\n  - " + "\n  - ".join(errors))

ranked_lists = {}
for name, run in runs.items():
    run = run.assign(rank=run["rank"].astype(int)).sort_values(["query_id", "rank"])
    ranked_lists[name] = {qid: list(zip(g["entity_id"], g["rank"])) for qid, g in run.groupby("query_id", sort=False)}
    print(f"{name}: {len(run):,} dòng, {run['query_id'].nunique()} truy vấn có kết quả, device {metas[name]['device']}")
print("✅ BM25 và Dense khớp nhau và khớp manifest.")
'''),
        md('''
        ## 2. Reciprocal Rank Fusion
        `score(d) = Σ_nguồn 1 / (RRF_K + rank_nguồn(d))` trên hai nguồn BM25 và Dense (tài liệu không có trong một nguồn thì không cộng phần đó).
        Sắp xếp giảm dần theo điểm, hòa điểm theo `entity_id`, giữ top `TOP_K`.
        Latency RRF chỉ tính phép hợp nhất trên hai danh sách đã nạp sẵn (batch = 1, warm-up `N_WARMUP`), chạy trên CPU.
        '''),
        code(r'''
def rrf_fuse(qid, _text=None):
    scores = {}
    for name in ("bm25", "dense"):
        for eid, rank in ranked_lists[name].get(qid, []):
            scores[eid] = scores.get(eid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:TOP_K]


query_items = list(zip(queries["query_id"], queries["query_text"]))
rrf_hits, rrf_latencies = measure_per_query(query_items, rrf_fuse, N_WARMUP, desc="RRF")
rrf_df = hits_to_run_df(rrf_hits, "rrf")
write_tsv(rrf_df, HYBRID_RESULTS_DIR / "rrf_run.tsv")
write_tsv(latency_df(rrf_latencies, "rrf", "cpu"), HYBRID_RESULTS_DIR / "rrf_latency.tsv")
print(f"RRF: {len(rrf_df):,} dòng | latency mean {np.mean(list(rrf_latencies.values())) * 1e3:.3f} ms")
display(rrf_df.head())
'''),
        md('''
        ## 3. Lấy `search_text` cho ứng viên
        Chỉ đọc các dòng có `entity_id` thuộc top `RERANK_TOP_N` của RRF (lọc ngay khi đọc parquet), không nạp cả corpus.
        '''),
        code(r'''
need_ids = sorted({eid for hits in rrf_hits.values() for eid, _ in hits[:RERANK_TOP_N]})
t0 = time.time()
cand_table = pq.read_table(CORPUS_PATH, columns=["entity_id", "search_text"], filters=[("entity_id", "in", need_ids)])
text_by_id = dict(zip(cand_table.column("entity_id").to_pylist(), cand_table.column("search_text").to_pylist()))
del cand_table
missing = [e for e in need_ids if e not in text_by_id]
if missing:
    raise RuntimeError(f"{len(missing)} entity ứng viên không có trong corpus, ví dụ {missing[:5]}")
print(f"Đọc {len(text_by_id):,} tài liệu ứng viên trong {time.time() - t0:.1f}s")
'''),
        md('''
        ## 4. Cross-Encoder reranking
        - Model được tải bằng `snapshot_download` vào `artifacts/reranker/` (chỉ là cache, không fine-tune; chỉ lấy file safetensors + config/tokenizer).
        - Với mỗi truy vấn: chấm điểm các cặp (query, `search_text`) của top `RERANK_TOP_N` ứng viên RRF, sắp xếp lại theo điểm (hòa điểm theo `entity_id`).
          Ứng viên sau vị trí `RERANK_TOP_N` (nếu có) giữ nguyên thứ tự RRF phía sau, điểm được đặt thấp hơn điểm CE nhỏ nhất để thứ tự theo điểm vẫn đúng.
        - Latency CE: chỉ phần chấm điểm (tokenize + forward) cho một truy vấn, `torch.cuda.synchronize()` khi dùng GPU, warm-up `N_WARMUP`.
        - Với `RERANK_TOP_N = TOP_K = 100`, tập 100 tài liệu không đổi nên **Recall@100 của CE bằng RRF**; CE chỉ đổi thứ tự.
        '''),
        code(r'''
# Chỉ tải trọng số PyTorch (safetensors) + config/tokenizer (~90 MB), bỏ các bản ONNX/OpenVINO/Flax (~750 MB)
ce_path = snapshot_download(CE_MODEL, cache_dir=str(RERANKER_DIR),
                            allow_patterns=["*.json", "*.txt", "model.safetensors"])
ce = CrossEncoder(ce_path, max_length=CE_MAX_LENGTH, device=CE_DEVICE)
if CE_DEVICE == "cuda" and CE_USE_FP16_ON_GPU:
    (ce if isinstance(ce, torch.nn.Module) else ce.model).half()
qtext_by_id = dict(query_items)
sync_fn = torch.cuda.synchronize if CE_DEVICE == "cuda" else None


def ce_score(qid, text):
    head = rrf_hits[qid][:RERANK_TOP_N]
    if not head:
        return np.array([], dtype=np.float32)
    pairs = [(text, text_by_id[eid]) for eid, _ in head]
    return np.asarray(ce.predict(pairs, batch_size=CE_BATCH_SIZE, show_progress_bar=False), dtype=np.float32)


ce_scores, ce_latencies = measure_per_query(query_items, ce_score, N_WARMUP, sync_fn=sync_fn, desc="Cross-Encoder")

ce_hits = {}
for qid, _ in query_items:
    cands = rrf_hits[qid]
    head = sorted(((eid, float(s)) for (eid, _), s in zip(cands[:RERANK_TOP_N], ce_scores[qid])),
                  key=lambda x: (-x[1], x[0]))
    floor = min((s for _, s in head), default=0.0)
    tail = [(eid, floor - 1.0 - j) for j, (eid, _) in enumerate(cands[RERANK_TOP_N:])]
    ce_hits[qid] = head + tail
ce_df = hits_to_run_df(ce_hits, "rrf_ce")
write_tsv(ce_df, HYBRID_RESULTS_DIR / "ce_run.tsv")
write_tsv(latency_df(ce_latencies, "cross_encoder", CE_DEVICE), HYBRID_RESULTS_DIR / "ce_latency.tsv")
print(f"CE: {len(ce_df):,} dòng | latency mean {np.mean(list(ce_latencies.values())) * 1e3:.1f} ms, "
      f"median {np.median(list(ce_latencies.values())) * 1e3:.1f} ms")
display(ce_df.head())
'''),
        md('## 5. `run_meta.json`'),
        code(r'''
run_meta = {
    "method": "hybrid",
    "outputs": {"rrf_run.tsv": "rrf", "ce_run.tsv": "rrf_ce", "rrf_latency.tsv": "rrf", "ce_latency.tsv": "cross_encoder"},
    "rrf": {"formula": "sum_s 1/(RRF_K + rank_s(d)), s ∈ {bm25, dense}", "rrf_k": RRF_K, "top_k": TOP_K,
            "tie_break": "entity_id tăng dần", "device": "cpu"},
    "cross_encoder": {"model": CE_MODEL, "fine_tuned": False, "rerank_top_n": RERANK_TOP_N, "max_length": CE_MAX_LENGTH,
                      "batch_size": CE_BATCH_SIZE, "fp16": CE_DEVICE == "cuda" and CE_USE_FP16_ON_GPU,
                      "input": "(query_text, search_text)", "device": CE_DEVICE,
                      "tail": "ứng viên sau RERANK_TOP_N giữ thứ tự RRF, điểm < điểm CE nhỏ nhất",
                      "cache_dir": str(RERANKER_DIR)},
    "note_recall": "RERANK_TOP_N = TOP_K nên tập top-100 của ce_run trùng rrf_run → Recall@100 không đổi" if RERANK_TOP_N >= TOP_K
                   else "RERANK_TOP_N < TOP_K: chỉ phần đầu được xếp lại",
    "top_k": TOP_K,
    "sources": {name: {"dir": str(SOURCES[name][0]), "method": metas[name].get("method"), "model": metas[name].get("model"),
                       "device": metas[name].get("device"), "created_at": metas[name].get("created_at")} for name in SOURCES},
    "corpus_fingerprint": corpus_fp,
    "query_fingerprint": query_fp,
    "n_queries": len(queries),
    "latency": {"batch_size": 1, "n_warmup": N_WARMUP, "timer": "time.perf_counter", "cuda_synchronize": sync_fn is not None,
                "rrf_includes": "hợp nhất 2 danh sách đã nạp", "ce_includes": "tokenize + forward Cross-Encoder cho top N",
                "excludes": "nạp run, nạp model, đọc text từ corpus"},
    "device": {"rrf": "cpu", "cross_encoder": CE_DEVICE},
    "runtime": runtime_info(),
    "created_at": now_iso(),
    "run_mode": RUN_MODE,
    "library_versions": lib_versions(LIBS),
}
write_json(run_meta, HYBRID_RESULTS_DIR / "run_meta.json")
print("Đã ghi vào", HYBRID_RESULTS_DIR, sorted(p.name for p in HYBRID_RESULTS_DIR.iterdir()))
'''),
    ]
    return nb(cells, gpu=True)


# ---------------------------------------------------------------------------
# 05 — Evaluation & analysis
# ---------------------------------------------------------------------------

def build_05():
    cells = [
        md('''
        # 05 · Đánh giá và phân tích

        **Mục tiêu:** tính MRR@10, NDCG@10, Recall@100 cho 4 cấu hình, kiểm định ý nghĩa thống kê, tổng hợp latency, vẽ biểu đồ và phân tích truy vấn tiêu biểu.

        | Cấu hình | Run |
        |---|---|
        | 1. BM25 | `results/bm25/run.tsv` |
        | 2. Dense | `results/dense/run.tsv` |
        | 3. BM25 + Dense (RRF) | `results/hybrid/rrf_run.tsv` |
        | 4. RRF + Cross-Encoder | `results/hybrid/ce_run.tsv` |

        | | |
        |---|---|
        | **Đầu vào** | `data/processed/{qrels.tsv, queries.tsv, corpus.parquet, manifest.json}` · 4 run + latency + `run_meta.json` ở trên |
        | **Đầu ra** | `results/evaluation/`: `metrics_*.csv`, `per_query_*.csv`, `significance_*.csv`, `latency_summary.csv`, `*.png`, `analysis.md` |
        | **Chạy trước** | `01` → `04` (cùng `RUN_MODE`) |
        | **Runtime Colab** | CPU |
        | **Thời gian ước tính** | vài phút (lần đầu `ranx` biên dịch numba ~1–2 phút) |

        Thư viện: [ranx](https://github.com/AmenRa/ranx) ([Bassani, 2022](https://link.springer.com/chapter/10.1007/978-3-030-99739-7_30)).
        Chỉ đọc kết quả trong thư mục của `RUN_MODE` hiện tại (smoke: `_smoke/results/`), không trộn smoke và full.
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD.replace("# True = tạo lại artifact dù đã tồn tại và hợp lệ",
                                 "# notebook này luôn tính lại, biến giữ cho thống nhất") + '''
MAIN_SPLIT = "test"           # split của bảng chính
TOP_K = 100                   # độ sâu run mong đợi
ALPHA = 0.05                  # mức ý nghĩa cho paired t-test
N_EXAMPLE_QUERIES = 8         # số truy vấn phân tích chi tiết (5–10)
N_SHOW_TOP = 5                # số tài liệu đầu hiển thị cho mỗi phương pháp
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code(["ranx==0.3.21"]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + r'''

import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)
import matplotlib
import matplotlib.pyplot as plt
from ranx import Qrels, Run, evaluate, compare

LIBS = ["ranx", "numba", "numpy", "pandas", "pyarrow", "matplotlib"]
print(lib_versions(LIBS))

METRICS = ["mrr@10", "ndcg@10", "recall@100"]
METHODS = [  # (key, nhãn, file run, giá trị cột method)
    ("bm25", "BM25", BM25_RESULTS_DIR / "run.tsv", "bm25"),
    ("dense", "Dense", DENSE_RESULTS_DIR / "run.tsv", "dense"),
    ("rrf", "BM25+Dense (RRF)", HYBRID_RESULTS_DIR / "rrf_run.tsv", "rrf"),
    ("rrf_ce", "RRF + Cross-Encoder", HYBRID_RESULTS_DIR / "ce_run.tsv", "rrf_ce"),
]
LABEL = {k_: label for k_, label, _, _ in METHODS}


def build_qrels(qrels_df):
    qd = {}
    for qid, eid, rel in qrels_df[["query_id", "entity_id", "relevance"]].itertuples(index=False):
        qd.setdefault(qid, {})[eid] = int(rel)
    return Qrels(qd)


def build_run(run_df, query_ids, name):
    """Điểm ranx lấy từ rank (1/rank) để thứ tự đúng như file run, không phụ thuộc thang điểm gốc."""
    rd = {}
    sub = run_df[run_df["query_id"].isin(query_ids)]
    for qid, eid, rank in sub[["query_id", "entity_id", "rank"]].itertuples(index=False):
        rd.setdefault(qid, {})[eid] = 1.0 / int(rank)
    return Run(rd, name=name)


def evaluate_split(qrels_df, run_dfs):
    """Trả về (bảng mean, bảng per-query, qrels ranx, các Run ranx).
    Mẫu số = mọi truy vấn có qrels trong split; truy vấn không có kết quả tính 0 (make_comparable)."""
    qrels = build_qrels(qrels_df)
    qids = set(qrels.keys())
    rows, per_query, ranx_runs = [], [], {}
    for key, run_df in run_dfs.items():
        run = build_run(run_df, qids, key)
        evaluate(qrels, run, METRICS, make_comparable=True)
        per_q = pd.DataFrame({m: pd.Series(run.scores[m]) for m in METRICS})
        if len(per_q) != len(qids):
            raise RuntimeError(f"{key}: số truy vấn được chấm ({len(per_q)}) ≠ số truy vấn có qrels ({len(qids)})")
        rows.append({"method": key, "label": LABEL.get(key, key), "n_queries": len(qids), **per_q.mean().to_dict()})
        per_query.append(per_q.rename_axis("query_id").reset_index().assign(method=key))
        ranx_runs[key] = run
    return pd.DataFrame(rows), pd.concat(per_query, ignore_index=True), qrels, ranx_runs
'''),
        md('''
        ## 0. Kiểm tra cách tính metric bằng ví dụ tính tay
        Qrels giả: `q1`: a=2, b=0, c=1 · `q2`: x=1 · `q3`: z=1. Run giả: `q1`: b, a, d · `q2`: y, x · `q3`: không có kết quả.

        - **MRR@10** (relevant = nhãn ≥ 1): q1 = 1/2 (b có nhãn 0 nên không tính), q2 = 1/2, q3 = 0 → trung bình 1/3.
        - **NDCG@10** (gain = nhãn, chiết khấu log2(rank+1)):
          q1: DCG = 0 + 2/log2(3) = 1.2619; IDCG = 2/1 + 1/log2(3) = 2.6309 → 0.4796.
          q2: DCG = 1/log2(3) = 0.6309; IDCG = 1 → 0.6309. q3 = 0 → trung bình 0.3702.
        - **Recall@100**: q1 = 1/2 (a, không có c), q2 = 1, q3 = 0 → trung bình 0.5.
        '''),
        code(r'''
toy_qrels = pd.DataFrame([("q1", "a", 2), ("q1", "b", 0), ("q1", "c", 1), ("q2", "x", 1), ("q3", "z", 1)],
                         columns=["query_id", "entity_id", "relevance"])
toy_run = pd.DataFrame([("q1", "b", 1), ("q1", "a", 2), ("q1", "d", 3), ("q2", "y", 1), ("q2", "x", 2)],
                       columns=["query_id", "entity_id", "rank"])
toy_mean, toy_per_query, _, _ = evaluate_split(toy_qrels, {"toy": toy_run})
L3 = np.log2(3)
expected_per_query = {
    "q1": {"mrr@10": 0.5, "ndcg@10": (2 / L3) / (2 + 1 / L3), "recall@100": 0.5},
    "q2": {"mrr@10": 0.5, "ndcg@10": 1 / L3, "recall@100": 1.0},
    "q3": {"mrr@10": 0.0, "ndcg@10": 0.0, "recall@100": 0.0},
}
got = toy_per_query.set_index("query_id")
for qid, exp in expected_per_query.items():
    for m, v in exp.items():
        assert np.isclose(got.loc[qid, m], v), (qid, m, got.loc[qid, m], v)
for m in METRICS:
    assert np.isclose(toy_mean.loc[0, m], np.mean([e[m] for e in expected_per_query.values()]))
print("✅ Metric khớp ví dụ tính tay:", toy_mean[METRICS].round(4).to_dict("records")[0])
'''),
        md('''
        ## 1. Đọc và kiểm tra dữ liệu
        Kiểm tra: manifest/qrels/queries khớp fingerprint; mỗi run đúng cột, đúng `method`, không trùng (query, entity),
        rank liên tục từ 1, mọi query_id có trong queries.tsv, `run_meta.json` cùng RUN_MODE và fingerprint; độ sâu 100.
        '''),
        code(r'''
require_files([QRELS_PATH, QUERIES_PATH, MANIFEST_PATH, CORPUS_PATH],
              f"Hãy chạy 01_data_preparation.ipynb trước với RUN_MODE='{RUN_MODE}'.")
manifest = read_json(MANIFEST_PATH)
if manifest.get("run_mode") != RUN_MODE:
    raise RuntimeError(f"manifest thuộc RUN_MODE='{manifest.get('run_mode')}' ≠ '{RUN_MODE}'")
queries = read_tsv(QUERIES_PATH)
qrels_df = read_tsv(QRELS_PATH)
qrels_df["relevance"] = qrels_df["relevance"].astype(int)
fps = manifest["fingerprints"]
assert query_fingerprint(queries) == fps["query_fingerprint"], "queries.tsv khác manifest"
assert qrels_fingerprint(qrels_df.astype({"relevance": str})) == fps["qrels_fingerprint"], "qrels.tsv khác manifest"
all_qids = set(queries["query_id"])
splits = sorted(qrels_df["split"].unique())
print("Split:", splits, "| truy vấn có qrels theo split:", qrels_df.groupby("split")["query_id"].nunique().to_dict())
print("Mức relevance:", sorted(qrels_df["relevance"].unique()))

meta_paths = {"bm25": BM25_RESULTS_DIR / "run_meta.json", "dense": DENSE_RESULTS_DIR / "run_meta.json",
              "rrf": HYBRID_RESULTS_DIR / "run_meta.json", "rrf_ce": HYBRID_RESULTS_DIR / "run_meta.json"}
nb_for = {"bm25": "02_bm25_baseline", "dense": "03_dense_retrieval", "rrf": "04_hybrid_reranking", "rrf_ce": "04_hybrid_reranking"}
require_files([p for _, _, p, _ in METHODS] + list(set(meta_paths.values())),
              "Chạy đủ các notebook 02, 03, 04 với cùng RUN_MODE (hoặc copy thư mục results/ tương ứng vào PROJECT_DIR).")

run_dfs, run_metas, problems, depth_rows = {}, {}, [], []
for key, label, path, method_value in METHODS:
    df = read_tsv(path)
    meta = read_json(meta_paths[key])
    run_metas[key] = meta
    if list(df.columns) != ["query_id", "entity_id", "rank", "score", "method"]:
        problems.append(f"{key}: cột sai {list(df.columns)}")
        continue
    df["rank"] = df["rank"].astype(int)
    if set(df["method"]) - {method_value}:
        problems.append(f"{key}: cột method có giá trị lạ {set(df['method'])}")
    if df.duplicated(["query_id", "entity_id"]).any():
        problems.append(f"{key}: có cặp (query_id, entity_id) trùng")
    ranks_ok = df.groupby("query_id")["rank"].apply(lambda r: sorted(r) == list(range(1, len(r) + 1))).all()
    if not ranks_ok:
        problems.append(f"{key}: rank không liên tục từ 1")
    if not set(df["query_id"]) <= all_qids:
        problems.append(f"{key}: có query_id ngoài queries.tsv")
    if meta.get("run_mode") != RUN_MODE:
        problems.append(f"{key}: run_meta.run_mode = {meta.get('run_mode')} (đang đánh giá {RUN_MODE})")
    if meta.get("corpus_fingerprint") != fps["corpus_fingerprint"] or meta.get("query_fingerprint") != fps["query_fingerprint"]:
        problems.append(f"{key}: fingerprint khác manifest → chạy lại {nb_for[key]}")
    if meta.get("n_queries") != len(queries):
        problems.append(f"{key}: run_meta.n_queries = {meta.get('n_queries')} ≠ {len(queries)}")
    depth = df.groupby("query_id").size().reindex(sorted(all_qids), fill_value=0)
    depth_rows.append({"method": key, "queries_with_results": int((depth > 0).sum()), "queries_total": len(all_qids),
                       "min_depth": int(depth.min()), "max_depth": int(depth.max()),
                       f"queries_depth_lt_{TOP_K}": int((depth < TOP_K).sum())})
    run_dfs[key] = df
if problems:
    raise RuntimeError("Dữ liệu run chưa hợp lệ:\n  - " + "\n  - ".join(problems))
depth_table = pd.DataFrame(depth_rows)
display(depth_table)
if (depth_table[f"queries_depth_lt_{TOP_K}"] > 0).any():
    print(f"⚠️ Có truy vấn với ít hơn {TOP_K} kết quả (vd BM25 chỉ trả tài liệu có điểm > 0). "
          "Các truy vấn này vẫn được tính, phần thiếu coi như không truy hồi được.")
print("✅ 4 run hợp lệ, cùng RUN_MODE và fingerprint.")
'''),
        md('''
        ## 2. Metric theo split
        Relevant = relevance ≥ 1 cho MRR@10 và Recall@100; NDCG@10 dùng nhãn 0/1/2 làm gain.
        Bảng chính là split `test`; kèm `validation` và `all` (gộp mọi split). Không tune tham số nào trên `test`.
        '''),
        code(r'''
split_sets = {s: qrels_df[qrels_df["split"] == s] for s in splits}
split_sets["all"] = qrels_df
results = {}
for split_name, qdf in split_sets.items():
    mean_df, per_q, ranx_qrels, ranx_runs = evaluate_split(qdf, run_dfs)
    results[split_name] = (mean_df, per_q, ranx_qrels, ranx_runs)
    mean_df.to_csv(EVAL_DIR / f"metrics_{split_name}.csv", index=False)
    per_q.to_csv(EVAL_DIR / f"per_query_{split_name}.csv", index=False)
    n_no_rel = sum(1 for q, d in ranx_qrels.to_dict().items() if max(d.values()) < 1)
    print(f"\n=== split: {split_name} ({mean_df['n_queries'].iloc[0]} truy vấn; {n_no_rel} truy vấn không có tài liệu relevance ≥ 1) ===")
    display(mean_df.set_index("label")[METRICS].round(4))
if MAIN_SPLIT not in results:
    raise RuntimeError(f"Không có split '{MAIN_SPLIT}' trong qrels: {splits}")
'''),
        md('''
        ## 3. Kiểm định ý nghĩa thống kê
        Paired t-test (`ranx.compare`, `stat_test="student"`) trên điểm từng truy vấn giữa mọi cặp cấu hình, mức ý nghĩa `ALPHA`.
        p-value = NaN khi hai cấu hình cho điểm giống hệt nhau trên mọi truy vấn (ví dụ Recall@100 của RRF và RRF + CE).
        '''),
        code(r'''
sig_tables = {}
for split_name, (mean_df, per_q, ranx_qrels, ranx_runs) in results.items():
    report = compare(ranx_qrels, runs=list(ranx_runs.values()), metrics=METRICS, max_p=ALPHA,
                     stat_test="student", make_comparable=True)
    rd = report.to_dict()
    means = mean_df.set_index("method")
    rows = []
    keys = list(ranx_runs)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            for m in METRICS:
                p = rd[a]["comparisons"][b][m]
                p = float(p) if p is not None else float("nan")
                rows.append({"method_a": a, "method_b": b, "metric": m, "mean_a": means.loc[a, m], "mean_b": means.loc[b, m],
                             "diff_b_minus_a": means.loc[b, m] - means.loc[a, m], "p_value": p,
                             "significant": bool(p < ALPHA) if not np.isnan(p) else False})
    sig = pd.DataFrame(rows)
    sig.to_csv(EVAL_DIR / f"significance_{split_name}.csv", index=False)
    sig_tables[split_name] = sig
print(f"Split {MAIN_SPLIT}:")
display(sig_tables[MAIN_SPLIT].round(4))
'''),
        md('''
        ## 4. Latency
        Thống kê mean / median / p95 (ms) cho từng bước. Latency cấu hình được cộng theo từng truy vấn, **giả định các bước chạy tuần tự**:
        cấu hình 3 = BM25 + Dense + RRF; cấu hình 4 = cấu hình 3 + Cross-Encoder.
        Latency chỉ gồm thời gian truy vấn (index/model đã nạp sẵn, có warm-up). Các bước có thể chạy trên thiết bị khác nhau
        (cột `device`: BM25 CPU, Dense encode GPU + FAISS CPU, CE GPU) và có thể ở các phiên Colab khác nhau → so sánh thận trọng.
        '''),
        code(r'''
LAT_FILES = {"bm25": BM25_RESULTS_DIR / "latency.tsv", "dense": DENSE_RESULTS_DIR / "latency.tsv",
             "rrf": HYBRID_RESULTS_DIR / "rrf_latency.tsv", "cross_encoder": HYBRID_RESULTS_DIR / "ce_latency.tsv"}
require_files(LAT_FILES.values(), "Thiếu file latency → chạy lại notebook 02/03/04 tương ứng.")
lat = {}
for step, path in LAT_FILES.items():
    df = read_tsv(path)
    if set(df["query_id"]) != all_qids:
        raise RuntimeError(f"{path.name}: không đủ truy vấn")
    lat[step] = df.assign(latency_seconds=df["latency_seconds"].astype(float))
wide = pd.DataFrame({step: df.set_index("query_id")["latency_seconds"] for step, df in lat.items()})
configs = {
    "bm25": wide["bm25"],
    "dense": wide["dense"],
    "rrf": wide["bm25"] + wide["dense"] + wide["rrf"],
    "rrf_ce": wide["bm25"] + wide["dense"] + wide["rrf"] + wide["cross_encoder"],
}


def stats_row(kind, name, label, series, device):
    ms = series * 1000
    return {"kind": kind, "name": name, "label": label, "device": device, "n_queries": len(ms),
            "mean_ms": ms.mean(), "median_ms": ms.median(), "p95_ms": ms.quantile(0.95)}


rows = [stats_row("step", s, s, wide[s], ";".join(sorted(lat[s]["device"].unique()))) for s in LAT_FILES]
config_devices = {"bm25": ["bm25"], "dense": ["dense"], "rrf": ["bm25", "dense", "rrf"],
                  "rrf_ce": ["bm25", "dense", "rrf", "cross_encoder"]}
for c, series in configs.items():
    dev = " + ".join(f"{s}[{';'.join(sorted(lat[s]['device'].unique()))}]" for s in config_devices[c])
    rows.append(stats_row("config", c, LABEL[c], series, dev))
latency_summary = pd.DataFrame(rows)
latency_summary.to_csv(EVAL_DIR / "latency_summary.csv", index=False)
display(latency_summary.round(3))
'''),
        md('''
        ## 5. Biểu đồ
        - `metric_comparison.png`: cột nhóm theo metric, mỗi màu một cấu hình (split chính).
        - `ndcg_vs_latency.png`: NDCG@10 (split chính) theo latency trung bình của cấu hình (trục log), mỗi điểm có nhãn tên.
        '''),
        code(r'''
COLORS = {"bm25": "#257de0", "dense": "#f47230", "rrf": "#00b894", "rrf_ce": "#f2a600"}  # cố định theo cấu hình
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
main_mean = results[MAIN_SPLIT][0].set_index("method")
n_main = int(main_mean["n_queries"].iloc[0])
mode_note = " — SMOKE (số liệu không có ý nghĩa)" if RUN_MODE == "smoke" else ""

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
keys = [k_ for k_, *_ in METHODS]
width = 0.8 / len(keys)
x = np.arange(len(METRICS))
for i, key in enumerate(keys):
    vals = [main_mean.loc[key, m] for m in METRICS]
    bars = ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width * 0.92, color=COLORS[key], label=LABEL[key],
                  edgecolor="white", linewidth=1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=TEXT)
ax.set_xticks(x, [{"mrr@10": "MRR@10", "ndcg@10": "NDCG@10", "recall@100": "Recall@100"}[m] for m in METRICS])
y_max = float(main_mean[METRICS].max().max())
ax.set_ylim(0, min(1.12, y_max * 1.15 + 0.03))  # chừa chỗ cho nhãn số trên cột
ax.set_yticks([t for t in np.arange(0, 1.01, 0.2) if t <= ax.get_ylim()[1]])
ax.set_ylabel("Giá trị metric")
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_title(f"So sánh 4 cấu hình — split {MAIN_SPLIT} ({n_main} truy vấn){mode_note}", color=TEXT, fontsize=11)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9)
fig.tight_layout()
fig.savefig(EVAL_DIR / "metric_comparison.png", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
lat_cfg = latency_summary[latency_summary["kind"] == "config"].set_index("name")
for key in keys:
    xm, y = lat_cfg.loc[key, "mean_ms"], main_mean.loc[key, "ndcg@10"]
    ax.scatter(xm, y, s=80, color=COLORS[key], edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"{LABEL[key]}\n{y:.3f} · {xm:.1f} ms", (xm, y), textcoords="offset points", xytext=(8, 4),
                fontsize=8, color=TEXT)
ax.set_xscale("log")
ax.set_xlabel("Latency trung bình mỗi truy vấn (ms, thang log; cấu hình 3–4 cộng tuần tự các bước)")
ax.set_ylabel(f"NDCG@10 ({MAIN_SPLIT})")
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.margins(x=0.35, y=0.25)
ax.set_title(f"Chất lượng và độ trễ{mode_note}", color=TEXT, fontsize=11)
fig.tight_layout()
fig.savefig(EVAL_DIR / "ndcg_vs_latency.png", bbox_inches="tight")
plt.show()
'''),
        md('''
        ## 6. Phân tích truy vấn tiêu biểu
        Chọn `N_EXAMPLE_QUERIES` truy vấn (ưu tiên split chính) có chênh lệch NDCG@10 giữa các cấu hình lớn nhất.
        Hiển thị top `N_SHOW_TOP` title của mỗi cấu hình kèm nhãn qrels (`–` = chưa được gán nhãn).
        '''),
        code(r'''
pq_main = results[MAIN_SPLIT][1]
pivot = pq_main.pivot(index="query_id", columns="method", values="ndcg@10")[keys]
spread = (pivot.max(axis=1) - pivot.min(axis=1)).sort_values(ascending=False)
example_qids = [q for q in spread.index if spread[q] > 0][:N_EXAMPLE_QUERIES]
if len(example_qids) < N_EXAMPLE_QUERIES:  # bổ sung từ các split khác nếu split chính không đủ
    pivot_all = results["all"][1].pivot(index="query_id", columns="method", values="ndcg@10")[keys]
    spread_all = (pivot_all.max(axis=1) - pivot_all.min(axis=1)).sort_values(ascending=False)
    example_qids += [q for q in spread_all.index if spread_all[q] > 0 and q not in example_qids][:N_EXAMPLE_QUERIES - len(example_qids)]
    pivot = pivot_all

top_by = {key: run_dfs[key][run_dfs[key]["query_id"].isin(example_qids) & (run_dfs[key]["rank"] <= N_SHOW_TOP)]
          for key in keys}
need = sorted({e for df in top_by.values() for e in df["entity_id"]})
title_tbl = pq.read_table(CORPUS_PATH, columns=["entity_id", "title"], filters=[("entity_id", "in", need)]) if need else None
title_by_id = dict(zip(title_tbl.column("entity_id").to_pylist(), title_tbl.column("title").to_pylist())) if need else {}
label_by = {(q, e): r for q, e, r in qrels_df[["query_id", "entity_id", "relevance"]].itertuples(index=False)}
qtext = dict(zip(queries["query_id"], queries["query_text"]))
qsplit = dict(zip(queries["query_id"], queries["split"]))

example_blocks = []
for qid in example_qids:
    n_rel = int(((qrels_df["query_id"] == qid) & (qrels_df["relevance"] >= 1)).sum())
    lines = [f"### `{qid}` ({qsplit.get(qid)}): “{qtext.get(qid, '')}”",
             f"Số tài liệu relevance ≥ 1 trong qrels: {n_rel}. NDCG@10: "
             + ", ".join(f"{LABEL[k_]} {pivot.loc[qid, k_]:.3f}" for k_ in keys), ""]
    table = {}
    for key in keys:
        sub = top_by[key][top_by[key]["query_id"] == qid].sort_values("rank")
        table[LABEL[key]] = [f"{title_by_id.get(e, e)} [{label_by.get((qid, e), '–')}]" for e in sub["entity_id"]]
    width_rows = max((len(v) for v in table.values()), default=0)
    lines.append("| # | " + " | ".join(table) + " |")
    lines.append("|---|" + "---|" * len(table))
    for r in range(width_rows):
        lines.append(f"| {r + 1} | " + " | ".join((v[r] if r < len(v) else "").replace("|", "/") for v in table.values()) + " |")
    example_blocks.append("\n".join(lines))
print(f"{len(example_qids)} truy vấn tiêu biểu.")
from IPython.display import Markdown
display(Markdown("\n\n".join(example_blocks)))
'''),
        md('''
        ## 7. Ghi `analysis.md`
        Nhận định được sinh tự động từ số liệu và p-value; chỉ nói "tốt hơn có ý nghĩa" khi p < `ALPHA`.
        '''),
        code(r'''
def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(out)


def compare_sentence(split_name, a, b, m):
    s = sig_tables[split_name]
    r = s[((s.method_a == a) & (s.method_b == b)) | ((s.method_a == b) & (s.method_b == a))]
    r = r[r.metric == m].iloc[0]
    mean_a = r.mean_a if r.method_a == a else r.mean_b
    mean_b = r.mean_b if r.method_a == a else r.mean_a
    diff = mean_b - mean_a
    if np.isnan(r.p_value):
        verdict = "không kiểm định được (điểm từng truy vấn giống hệt)"
    elif r.p_value < ALPHA:
        verdict = f"khác biệt **có ý nghĩa thống kê** (p = {r.p_value:.4f} < {ALPHA})"
    else:
        verdict = f"khác biệt **không có ý nghĩa thống kê** (p = {r.p_value:.4f} ≥ {ALPHA})"
    direction = "cao hơn" if diff > 0 else ("thấp hơn" if diff < 0 else "bằng")
    return f"{LABEL[b]} {direction} {LABEL[a]} về {m.upper()}: {mean_b:.4f} so với {mean_a:.4f} (Δ = {diff:+.4f}); {verdict}."


def is_better(split_name, a, b, m):
    s = sig_tables[split_name]
    r = s[(s.method_a == a) & (s.method_b == b) & (s.metric == m)].iloc[0]
    return r.diff_b_minus_a > 0 and not np.isnan(r.p_value) and r.p_value < ALPHA


main = MAIN_SPLIT
rq1_ok = all(is_better(main, a, "rrf", "ndcg@10") for a in ("bm25", "dense"))
rq2_ok = is_better(main, "rrf", "rrf_ce", "ndcg@10")
rrf_recall = results[main][1].query("method == 'rrf'").set_index("query_id")["recall@100"]
ce_recall = results[main][1].query("method == 'rrf_ce'").set_index("query_id")["recall@100"]
lat_steps = latency_summary.set_index(["kind", "name"])
ce_step = lat_steps.loc[("step", "cross_encoder")]

doc = [f"# Phân tích kết quả — RUN_MODE = `{RUN_MODE}`", ""]
if RUN_MODE == "smoke":
    doc += ["> ⚠️ **Chạy thử (smoke)**: chỉ vài truy vấn và một corpus con nhỏ. Số liệu dưới đây chỉ để kiểm tra pipeline, "
            "**không dùng cho báo cáo**.", ""]
doc += [f"- Thời điểm: {now_iso()}",
        f"- corpus_fingerprint: `{fps['corpus_fingerprint']}` ({manifest['counts']['corpus_docs']:,} tài liệu)",
        f"- query_fingerprint: `{fps['query_fingerprint']}`",
        "- Số truy vấn có qrels theo split: " + ", ".join(f"{s}: {int(results[s][0]['n_queries'].iloc[0])}" for s in splits),
        f"- Metric tính bằng ranx; relevant = relevance ≥ 1 cho MRR@10, Recall@100; NDCG@10 dùng nhãn 0/1/2. "
        f"Truy vấn không có kết quả tính 0.", ""]
doc += [f"## 1. Bảng chính — split `{main}`", "", md_table(results[main][0][["label", "n_queries"] + METRICS]), ""]
for s in [x for x in results if x != main]:
    doc += [f"### Split `{s}`", "", md_table(results[s][0][["label", "n_queries"] + METRICS]), ""]
doc += ["## 2. Độ sâu run", "", md_table(depth_table), ""]
doc += [f"## 3. Kiểm định ý nghĩa (paired t-test, ranx.compare, α = {ALPHA}) — split `{main}`", "",
        md_table(sig_tables[main].assign(significant=sig_tables[main]["significant"].map({True: "có", False: "không"}))), ""]
doc += ["## 4. Trả lời câu hỏi nghiên cứu (tự động từ số liệu split chính)", "",
        "**RQ1 — Hybrid (BM25 + Dense + RRF) có tốt hơn từng phương pháp riêng lẻ?**", ""]
doc += [f"- {compare_sentence(main, a, 'rrf', m)}" for a in ("bm25", "dense") for m in METRICS]
doc += ["", ("→ Số liệu ủng hộ: RRF có NDCG@10 cao hơn cả BM25 và Dense với khác biệt có ý nghĩa thống kê."
             if rq1_ok else "→ Chưa đủ bằng chứng để khẳng định RRF tốt hơn cả hai phương pháp riêng lẻ về NDCG@10 "
                            "(cần chênh lệch dương và p < α với cả hai)."), ""]
doc += ["**RQ2 — Cross-Encoder có cải thiện thứ hạng cuối? Tốn thêm bao nhiêu latency?**", ""]
doc += [f"- {compare_sentence(main, 'rrf', 'rrf_ce', m)}" for m in ("mrr@10", "ndcg@10")]
rerank_n = run_metas["rrf_ce"].get("cross_encoder", {}).get("rerank_top_n")
recall_same = bool(np.allclose(rrf_recall.sort_index(), ce_recall.sort_index()))
doc += [f"- Recall@100: CE chỉ xếp lại {rerank_n} ứng viên đầu của RRF (không thêm/bớt tài liệu) nên tập top-100 không đổi; "
        f"Recall@100 giống hệt RRF trên mọi truy vấn: {'có' if recall_same else 'KHÔNG — cần kiểm tra'}.",
        f"- Latency thêm của Cross-Encoder (device {ce_step['device']}): mean {ce_step['mean_ms']:.1f} ms, "
        f"median {ce_step['median_ms']:.1f} ms, p95 {ce_step['p95_ms']:.1f} ms mỗi truy vấn.", "",
        ("→ Số liệu ủng hộ: Cross-Encoder cải thiện NDCG@10 có ý nghĩa thống kê so với RRF."
         if rq2_ok else "→ Chưa đủ bằng chứng để khẳng định Cross-Encoder cải thiện NDCG@10 so với RRF."), ""]
doc += ["## 5. Latency (ms / truy vấn)", "",
        "Chỉ thời gian truy vấn (đã nạp index/model, warm-up 5 truy vấn, batch = 1). Cấu hình 3 = BM25 + Dense + RRF, "
        "cấu hình 4 = cấu hình 3 + Cross-Encoder, giả định chạy tuần tự. Các bước có thể chạy trên thiết bị/phiên khác nhau "
        "(cột device) nên cần so sánh thận trọng.", "",
        md_table(latency_summary[["kind", "label", "device", "n_queries", "mean_ms", "median_ms", "p95_ms"]], "{:.2f}"), ""]
doc += ["## 6. Biểu đồ", "", "![metric](metric_comparison.png)", "", "![ndcg vs latency](ndcg_vs_latency.png)", ""]
doc += [f"## 7. Truy vấn tiêu biểu ({len(example_qids)} truy vấn có chênh lệch NDCG@10 lớn nhất)", "",
        "Nhãn trong ngoặc vuông: relevance trong qrels (2 = rất liên quan, 1 = liên quan, 0 = không liên quan, – = chưa gán nhãn).", ""]
doc += ["\n\n".join(example_blocks), ""]
doc += ["## 8. Giả định và lưu ý", "",
        "- Không tune tham số nào trên `test`; RRF_K = 60 và RERANK_TOP_N theo cấu hình mặc định.",
        "- BM25 chỉ trả tài liệu có điểm > 0 nên có thể có ít hơn 100 kết quả; phần thiếu coi như không truy hồi được.",
        "- Thứ tự dùng để tính metric lấy từ cột `rank` của file run (điểm ranx = 1/rank).",
        "- Tài liệu chưa có nhãn trong qrels được coi là không liên quan (chuẩn của BEIR)."]
(EVAL_DIR / "analysis.md").write_text("\n".join(doc), encoding="utf-8")
print("Đã ghi", EVAL_DIR / "analysis.md")
print(sorted(p.name for p in EVAL_DIR.iterdir()))
'''),
    ]
    return nb(cells)


# ---------------------------------------------------------------------------
# 06 — Demo Gradio (không tham gia đánh giá)
# ---------------------------------------------------------------------------

def build_06():
    cells = [
        md('''
        # 06 · Demo tìm kiếm thực thể DBpedia (Gradio)

        **Mục tiêu:** giao diện web nhập truy vấn tiếng Anh, so sánh kết quả của 4 cấu hình (BM25, Dense, Hybrid RRF, RRF + Cross-Encoder) và latency từng bước.
        Notebook này **không tham gia đánh giá**; số liệu cho báo cáo vẫn lấy từ `results/evaluation/` (notebook 05).

        | | |
        |---|---|
        | **Đầu vào** | `artifacts/bm25_index/`, `artifacts/dense_index/`, `artifacts/reranker/`, `data/processed/{corpus.parquet, queries.tsv, manifest.json}`, `results/{bm25,dense,hybrid}/run_meta.json` + các run (để kiểm tra) |
        | **Đầu ra** | không ghi gì vào Drive; cache trên ổ local `/content/` (index FAISS, corpus dạng Arrow) |
        | **Chạy trước** | `01` → `04` (cùng `RUN_MODE`) |
        | **Runtime Colab** | **GPU (T4)** — cùng loại thiết bị với lúc chạy 03/04 để kết quả khớp |
        | **Thời gian khởi động** | smoke: ~1 phút · full: ~5–15 phút (copy index ~3,6 GB, tạo cache corpus) |

        Dùng **đúng** chỉ mục, tokenizer, model và tham số đã lưu bởi notebook 02/03/04 (đọc từ `bm25_meta.json`, `index_meta.json`, `run_meta.json`),
        nạp **một lần** khi khởi động. Trước khi mở giao diện, notebook kiểm tra: với vài truy vấn benchmark, top 10 của demo phải trùng
        `run.tsv`, `rrf_run.tsv`, `ce_run.tsv` đã lưu. Thư viện giao diện: [Gradio](https://www.gradio.app).
        '''),
        md('## Cấu hình'),
        code(CONFIG_HEAD.replace("# True = tạo lại artifact dù đã tồn tại và hợp lệ",
                                 "# True = tạo lại cache corpus trên ổ local") + '''
DESC_CHARS = 200              # cắt ngắn abstract khi hiển thị
RERANK_TOP_N_OVERRIDE = None  # None = dùng đúng giá trị của NB04; vd 30 để chạy CPU nhanh hơn (khi đó bỏ qua kiểm tra CE)
VERIFY_N_QUERIES = 5          # số truy vấn benchmark dùng để kiểm tra demo khớp run đã lưu
VERIFY_TOP = 10               # so sánh top bao nhiêu kết quả
LOCAL_CACHE_DIR = "/content/dense_cache"  # Colab: nơi copy index.faiss (giống NB03)
DEMO_CACHE_DIR = "/content/demo_cache"    # Colab: cache corpus dạng Arrow để get_docs đọc đúng các dòng cần
LAUNCH_SHARE = True           # Colab: tạo link công khai *.gradio.live (hết hạn sau ~72 giờ)
'''),
        ENV_MD, ENV_CODE,
        INSTALL_MD, install_code(["gradio==6.33.1", "bm25s==0.3.17", "PyStemmer==3.2.1", "faiss-cpu==1.16.1"]),
        md('## Thư viện và hàm tiện ích'),
        code(HELPERS_CODE + r'''

import tempfile
import torch
import faiss
import bm25s
import Stemmer
import gradio as gr
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, CrossEncoder

print(lib_versions(["gradio", "bm25s", "PyStemmer", "faiss-cpu", "sentence-transformers", "torch", "pyarrow"]))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Thiết bị:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
LOCAL_CACHE_ROOT = Path(tempfile.gettempdir()) / "dbpedia_demo_cache" / RUN_MODE  # chỉ dùng khi chạy local
'''),
        md('''
        ## 1. Đọc tham số đã lưu và kiểm tra tính nhất quán
        Mọi artifact phải cùng `RUN_MODE` và cùng `corpus_fingerprint` / `query_fingerprint` với `manifest.json`.
        Tham số (`TOP_K`, `RRF_K`, Cross-Encoder, model dense…) lấy từ file meta, không gõ lại bằng tay.
        '''),
        code(r'''
META_FILES = {
    "manifest": MANIFEST_PATH,
    "bm25_index": BM25_INDEX_DIR / "bm25_meta.json",
    "dense_index": DENSE_INDEX_DIR / "index_meta.json",
    "bm25": BM25_RESULTS_DIR / "run_meta.json",
    "dense": DENSE_RESULTS_DIR / "run_meta.json",
    "hybrid": HYBRID_RESULTS_DIR / "run_meta.json",
}
require_files(list(META_FILES.values()) + [CORPUS_PATH, QUERIES_PATH, DENSE_INDEX_DIR / "index.faiss",
              DENSE_INDEX_DIR / "entity_ids.npy", BM25_INDEX_DIR / "entity_ids.npy"],
              f"Chạy đủ notebook 01 → 04 với RUN_MODE='{RUN_MODE}' trước khi mở demo.")
metas = {name: read_json(p) for name, p in META_FILES.items()}
manifest = metas["manifest"]
corpus_fp = manifest["fingerprints"]["corpus_fingerprint"]
query_fp = manifest["fingerprints"]["query_fingerprint"]
N_DOCS = manifest["counts"]["corpus_docs"]

problems = []
for name in ["manifest", "bm25", "dense", "hybrid"]:
    if metas[name].get("run_mode") != RUN_MODE:
        problems.append(f"{name}: run_mode = {metas[name].get('run_mode')} ≠ {RUN_MODE}")
for name in ["bm25_index", "dense_index", "bm25", "dense", "hybrid"]:
    if metas[name].get("corpus_fingerprint") != corpus_fp:
        problems.append(f"{name}: corpus_fingerprint khác manifest")
for name in ["bm25", "dense", "hybrid"]:
    if metas[name].get("query_fingerprint") != query_fp:
        problems.append(f"{name}: query_fingerprint khác manifest")
top_ks = {name: metas[name].get("top_k") for name in ["bm25", "dense", "hybrid"]}
if len(set(top_ks.values())) != 1:
    problems.append(f"top_k khác nhau giữa các notebook: {top_ks}")
if problems:
    raise RuntimeError("Artifact chưa nhất quán:\n  - " + "\n  - ".join(problems))

TOP_K = top_ks["bm25"]
CANDIDATES = TOP_K                       # số ứng viên lấy từ mỗi nguồn BM25 / Dense (giống NB02/03)
RRF_K = metas["hybrid"]["rrf"]["rrf_k"]  # giống NB04
CE_CFG = metas["hybrid"]["cross_encoder"]
RERANK_TOP_N = RERANK_TOP_N_OVERRIDE or CE_CFG["rerank_top_n"]
print(f"N_DOCS={N_DOCS:,} | CANDIDATES={CANDIDATES} | RRF_K={RRF_K} | RERANK_TOP_N={RERANK_TOP_N} "
      f"(NB04: {CE_CFG['rerank_top_n']})")
'''),
        md('''
        ## 2. BM25 — giống notebook 02
        Nạp chỉ mục bm25s bằng mmap, tokenizer với cùng stopwords/stemmer và vocab đã lưu. Chỉ giữ tài liệu có điểm > 0, hòa điểm xếp theo `entity_id`;
        truy vấn không còn token nào cho kết quả rỗng.
        '''),
        code(r'''
t0 = time.time()
BM25_PARAMS = metas["bm25_index"]["params"]
stemmer = Stemmer.Stemmer(BM25_PARAMS["stemmer"].split(":", 1)[1])
retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), mmap=True)
tokenizer = bm25s.tokenization.Tokenizer(stopwords=BM25_PARAMS["stopwords"], stemmer=stemmer)
tokenizer.load_vocab(str(BM25_INDEX_DIR))
tokenizer.load_stopwords(str(BM25_INDEX_DIR))
EMPTY_TOKEN_ID = tokenizer.get_vocab_dict().get("")
ENTITY_IDS = np.load(BM25_INDEX_DIR / "entity_ids.npy", allow_pickle=True)  # vị trí → entity_id (thứ tự corpus.parquet)
if len(ENTITY_IDS) != N_DOCS:
    raise RuntimeError("Số tài liệu trong chỉ mục BM25 khác manifest.")


def bm25_retrieve(query, k):
    """-> list[(entity_id, score)], giống bm25_search của NB02."""
    k = min(k, N_DOCS)
    q_ids = tokenizer.tokenize([query], update_vocab=False, return_as="ids", show_progress=False)[0]
    q_ids = [i for i in q_ids if i != EMPTY_TOKEN_ID]
    if not q_ids:
        return []
    docs, scores = retriever.retrieve([q_ids], k=k, show_progress=False)
    hits = [(ENTITY_IDS[d], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
    return sorted(hits, key=lambda h: (-h[1], h[0]))


print(f"BM25 sẵn sàng ({time.time() - t0:.1f}s): k1={BM25_PARAMS['k1']}, b={BM25_PARAMS['b']}, "
      f"stopwords={BM25_PARAMS['stopwords']}, stemmer={BM25_PARAMS['stemmer']}")
'''),
        md('''
        ## 3. Dense — giống notebook 03
        Copy `index.faiss` từ Drive sang ổ local rồi mới nạp. Cùng model, `max_seq_length`, chuẩn hóa embedding, inner product;
        fp16 khi có GPU **và** NB03 đã encode bằng fp16. Nếu thiết bị/độ chính xác khác lúc chạy NB03, điểm có thể lệch rất nhỏ (cảnh báo bên dưới).
        '''),
        code(r'''
t0 = time.time()
DENSE_META = metas["dense_index"]
DENSE_PARAMS = metas["dense"]["params"]
INDEX_PATH = DENSE_INDEX_DIR / "index.faiss"
cache_dir = Path(LOCAL_CACHE_DIR) if IN_COLAB else LOCAL_CACHE_ROOT / "dense"
cache_dir.mkdir(parents=True, exist_ok=True)
local_index = cache_dir / "index.faiss"
if not local_index.exists() or local_index.stat().st_size != INDEX_PATH.stat().st_size:
    t_copy = time.time()
    shutil.copy(INDEX_PATH, local_index)
    print(f"Copy index.faiss → {local_index} ({INDEX_PATH.stat().st_size / 1e9:.2f} GB, {time.time() - t_copy:.0f}s)")
index = faiss.read_index(str(local_index))
dense_ids = np.load(DENSE_INDEX_DIR / "entity_ids.npy", allow_pickle=True)
if index.ntotal != N_DOCS or len(dense_ids) != N_DOCS or not (dense_ids == ENTITY_IDS).all():
    raise RuntimeError("Chỉ mục FAISS / entity_ids.npy không khớp chỉ mục BM25 hoặc manifest.")
del dense_ids  # hai mảng giống nhau → dùng chung ENTITY_IDS

USE_FP16 = DEVICE == "cuda" and DENSE_PARAMS["fp16_encode"]
model = SentenceTransformer(DENSE_META["model"], device=DEVICE)
model.max_seq_length = DENSE_META["max_seq_length"]
if USE_FP16:
    model.half()
eval_device = metas["dense"]["device"]
if f"encode={DEVICE}" not in eval_device or USE_FP16 != DENSE_PARAMS["fp16_encode"]:
    print(f"⚠️ NB03 encode truy vấn trên '{eval_device}' (fp16={DENSE_PARAMS['fp16_encode']}), demo dùng {DEVICE} (fp16={USE_FP16}) "
          "→ điểm dense có thể lệch rất nhỏ, kiểm tra ở mục 6 có thể báo khác ở các vị trí gần hòa điểm.")


def dense_retrieve(query, k):
    """-> list[(entity_id, score)], giống dense_search của NB03."""
    k = min(k, index.ntotal)
    q = model.encode([query], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    scores, idx = index.search(q.astype(np.float32), k)
    hits = [(ENTITY_IDS[j], float(s)) for j, s in zip(idx[0], scores[0]) if j >= 0]
    return sorted(hits, key=lambda h: (-h[1], h[0]))


print(f"Dense sẵn sàng ({time.time() - t0:.1f}s): {DENSE_META['model']}, max_seq_length={model.max_seq_length}, "
      f"{DENSE_META['index_type']} ({index.ntotal:,} vector), fp16={USE_FP16}")
'''),
        md('''
        ## 4. Cross-Encoder — giống notebook 04
        Cùng model, `max_length`, `batch_size`, fp16 như `run_meta.json` của NB04; model lưu dạng file thật (không symlink) trong `artifacts/reranker/cross-encoder--ms-marco-MiniLM-L-6-v2/`, tự tải lại nếu file trọng số hỏng.
        '''),
        code(r'''
t0 = time.time()
# local_dir: ghi file thật. Cache kiểu HF (cache_dir) dùng symlink snapshots → blobs, mà Google Drive
# không lưu được symlink (file chỉ còn ~76 byte → "SafetensorError: header too large").
ce_dir = RERANKER_DIR / CE_CFG["model"].replace("/", "--")
ce_weights = ce_dir / "model.safetensors"
ce_broken = ce_weights.exists() and ce_weights.stat().st_size < 1_000_000
if ce_broken:
    print(f"⚠️ {ce_weights} chỉ có {ce_weights.stat().st_size} byte (hỏng/symlink) → tải lại.")
ce_path = snapshot_download(CE_CFG["model"], local_dir=str(ce_dir), force_download=ce_broken,
                            allow_patterns=["*.json", "*.txt", "model.safetensors"])
ce = CrossEncoder(ce_path, max_length=CE_CFG["max_length"], device=DEVICE)
if DEVICE == "cuda" and CE_CFG["fp16"]:
    (ce if isinstance(ce, torch.nn.Module) else ce.model).half()


def ce_scores(query, texts):
    """-> list[float], giống ce_score của NB04 (cặp (query, search_text), cùng batch_size)."""
    if not texts:
        return []
    pairs = [(query, t) for t in texts]
    s = np.asarray(ce.predict(pairs, batch_size=CE_CFG["batch_size"], show_progress_bar=False), dtype=np.float32)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return s.tolist()


print(f"Cross-Encoder sẵn sàng ({time.time() - t0:.1f}s): {CE_CFG['model']}, max_length={CE_CFG['max_length']}, "
      f"batch_size={CE_CFG['batch_size']}, fp16={DEVICE == 'cuda' and CE_CFG['fp16']} (NB04 chạy trên {CE_CFG['device']})")
'''),
        md('''
        ## 5. `get_docs` — chỉ đọc các dòng cần của corpus
        `corpus.parquet` nén theo row group 100.000 dòng nên không đọc ngẫu nhiên từng dòng được. Khi khởi động, notebook chép
        `corpus.parquet` (một lần, theo batch, ít RAM) thành file Arrow không nén trên ổ local, rồi `memory_map` file đó;
        `get_docs` lấy đúng các dòng cần theo vị trí (`take`), không nạp cả corpus vào RAM. Cache được dùng lại nếu fingerprint khớp.
        '''),
        code(r'''
t0 = time.time()
corpus_cache_dir = Path(DEMO_CACHE_DIR) / RUN_MODE if IN_COLAB else LOCAL_CACHE_ROOT / "corpus"
corpus_cache_dir.mkdir(parents=True, exist_ok=True)
CORPUS_CACHE = corpus_cache_dir / "corpus.arrow"
CORPUS_CACHE_META = corpus_cache_dir / "corpus_cache_meta.json"
DOC_COLUMNS = ["entity_id", "title", "text", "search_text"]

cache_ok = (CORPUS_CACHE.exists() and CORPUS_CACHE_META.exists()
            and read_json(CORPUS_CACHE_META).get("corpus_fingerprint") == corpus_fp
            and read_json(CORPUS_CACHE_META).get("n_rows") == N_DOCS)
if FORCE_REBUILD or not cache_ok:
    pf = pq.ParquetFile(CORPUS_PATH)
    tmp = CORPUS_CACHE.with_suffix(".tmp")
    offset = 0
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, pf.schema_arrow.empty_table().select(DOC_COLUMNS).schema) as writer:
        for batch in tqdm(pf.iter_batches(batch_size=100_000, columns=DOC_COLUMNS), total=pf.metadata.num_row_groups,
                          desc="corpus → Arrow"):
            ids = batch.column("entity_id").to_pylist()
            if ids != ENTITY_IDS[offset:offset + len(ids)].tolist():
                raise RuntimeError("Thứ tự corpus.parquet khác entity_ids.npy của chỉ mục.")
            writer.write_batch(batch)
            offset += len(ids)
    os.replace(tmp, CORPUS_CACHE)
    write_json({"corpus_fingerprint": corpus_fp, "n_rows": offset, "created_at": now_iso()}, CORPUS_CACHE_META)
    print(f"Tạo cache corpus {CORPUS_CACHE} ({CORPUS_CACHE.stat().st_size / 1e9:.2f} GB)")
corpus_mm = pa.ipc.open_file(pa.memory_map(str(CORPUS_CACHE), "r")).read_all()  # zero-copy, không nạp vào RAM
if corpus_mm.num_rows != N_DOCS:
    raise RuntimeError("Cache corpus sai số dòng; đặt FORCE_REBUILD=True.")
POS = {eid: i for i, eid in enumerate(ENTITY_IDS)}


def get_docs(entity_ids):
    """-> dict[entity_id, {"title", "text", "search_text"}], chỉ đọc các dòng cần."""
    ids = [e for e in dict.fromkeys(entity_ids) if e in POS]
    if not ids:
        return {}
    rows = corpus_mm.take(pa.array([POS[e] for e in ids], type=pa.int64())).to_pylist()
    out = {}
    for eid, r in zip(ids, rows):
        if r["entity_id"] != eid:
            raise RuntimeError(f"Cache corpus lệch vị trí tại {eid}; đặt FORCE_REBUILD=True.")
        out[eid] = {"title": r["title"], "text": r["text"], "search_text": r["search_text"]}
    return out


_probe = get_docs([ENTITY_IDS[0], ENTITY_IDS[-1]])
print(f"get_docs sẵn sàng ({time.time() - t0:.1f}s). Ví dụ: {ENTITY_IDS[0]} → {_probe[ENTITY_IDS[0]]['title']!r}")
'''),
        md('''
        ## 6. Pipeline (theo `demo_gradio.py`)
        `rrf_fuse` giống NB04: `1/(RRF_K + rank)` trên hai nguồn, hòa điểm theo `entity_id`, giữ top `CANDIDATES`.
        Cross-Encoder chấm lại top `RERANK_TOP_N`, phần sau giữ thứ tự RRF. Latency đo bằng `time.perf_counter()` cho từng bước
        (một lần chạy, không warm-up, nên chỉ để tham khảo; số liệu chính thức ở notebook 05).
        '''),
        code(r'''
def rrf_fuse(ranked_lists, k=RRF_K, top_k=CANDIDATES):
    scores = {}
    for ranked in ranked_lists:
        for rank, (eid, _) in enumerate(ranked, start=1):
            scores[eid] = scores.get(eid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def run_pipeline(query):
    """Chạy cả pipeline một lần, trả về kết quả 4 cấu hình + thời gian từng bước (ms)."""
    t = {}

    s = time.perf_counter()
    bm25 = bm25_retrieve(query, CANDIDATES)
    t["BM25"] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    dense = dense_retrieve(query, CANDIDATES)
    t["Dense"] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    rrf = rrf_fuse([bm25, dense])
    t["RRF"] = (time.perf_counter() - s) * 1000

    head, tail = rrf[:RERANK_TOP_N], rrf[RERANK_TOP_N:]
    docs = get_docs([eid for eid, _ in head])
    s = time.perf_counter()
    scores = ce_scores(query, [docs[eid]["search_text"] for eid, _ in head])
    t["Cross-Encoder"] = (time.perf_counter() - s) * 1000
    reranked = sorted(zip([eid for eid, _ in head], scores), key=lambda x: (-x[1], x[0]))
    ce_ranked = reranked + tail  # phần sau top N giữ thứ tự RRF, giống NB04

    results = {
        "BM25": bm25,
        "Dense": dense,
        "Hybrid RRF": rrf,
        "Hybrid + Cross-Encoder": ce_ranked,
    }
    return results, t


def to_table(ranked, top_k, docs):
    rows = []
    for i, (eid, score) in enumerate(ranked[:top_k], start=1):
        d = docs.get(eid, {})
        text = d.get("text", "")
        rows.append({
            "Rank": i,
            "Title": d.get("title", ""),
            "Description": text[:DESC_CHARS] + ("…" if len(text) > DESC_CHARS else ""),
            "Score": round(float(score), 4),
            "Entity ID": eid,
        })
    return pd.DataFrame(rows, columns=["Rank", "Title", "Description", "Score", "Entity ID"])


METHODS = ["BM25", "Dense", "Hybrid RRF", "Hybrid + Cross-Encoder"]


def search(query, top_k):
    empty = pd.DataFrame(columns=["Rank", "Title", "Description", "Score", "Entity ID"])
    query = (query or "").strip()
    if not query:
        return ("Nhập truy vấn tiếng Anh.", pd.DataFrame(), *[empty] * 4)
    try:
        top_k = int(top_k)
        results, t = run_pipeline(query)
        need = {eid for m in METHODS for eid, _ in results[m][:top_k]}
        docs = get_docs(list(need))

        compare = pd.DataFrame({
            m: [docs.get(eid, {}).get("title", eid) for eid, _ in results[m][:top_k]]
               + [""] * (top_k - len(results[m][:top_k]))
            for m in METHODS
        })
        compare.index = range(1, top_k + 1)

        latency = (
            f"**Latency (ms):** BM25 {t['BM25']:.1f} · Dense {t['Dense']:.1f} · "
            f"RRF {t['RRF']:.2f} · Cross-Encoder {t['Cross-Encoder']:.1f}  \n"
            f"Cộng dồn: RRF = {t['BM25'] + t['Dense'] + t['RRF']:.1f} · "
            f"RRF + CE = {sum(t.values()):.1f}"
        )
        return (latency, compare.reset_index(names="Rank"),
                *[to_table(results[m], top_k, docs) for m in METHODS])
    except Exception as e:  # hiện lỗi trên giao diện thay vì treo
        return (f"⚠️ Lỗi: {type(e).__name__}: {e}", pd.DataFrame(), *[empty] * 4)
'''),
        md('''
        ## 7. Kiểm tra: demo khớp run đã lưu
        Với `VERIFY_N_QUERIES` truy vấn benchmark (chọn cố định, chia theo split), so sánh top `VERIFY_TOP` entity của demo với
        `results/bm25/run.tsv`, `results/dense/run.tsv`, `results/hybrid/rrf_run.tsv`, `results/hybrid/ce_run.tsv`.
        Nếu khác, notebook dừng và in chỗ khác để không mở một demo không khớp với số liệu đánh giá.
        '''),
        code(r'''
SAVED_RUNS = {"BM25": BM25_RESULTS_DIR / "run.tsv", "Dense": DENSE_RESULTS_DIR / "run.tsv",
              "Hybrid RRF": HYBRID_RESULTS_DIR / "rrf_run.tsv", "Hybrid + Cross-Encoder": HYBRID_RESULTS_DIR / "ce_run.tsv"}
saved_top = {}
for m, path in SAVED_RUNS.items():
    df = read_tsv(path)
    df = df.assign(rank=df["rank"].astype(int)).sort_values(["query_id", "rank"])
    saved_top[m] = {qid: g["entity_id"].tolist()[:VERIFY_TOP] for qid, g in df.groupby("query_id", sort=False)}

queries = read_tsv(QUERIES_PATH)
rng = np.random.default_rng(0)
verify_qids = []
for i, (split, g) in enumerate(queries.groupby("split")):
    n_take = VERIFY_N_QUERIES // queries["split"].nunique() + (1 if i < VERIFY_N_QUERIES % queries["split"].nunique() else 0)
    verify_qids += rng.choice(sorted(g["query_id"]), size=min(n_take, len(g)), replace=False).tolist()
qtext = dict(zip(queries["query_id"], queries["query_text"]))

rows, mismatches = [], []
for qid in verify_qids:
    results, t = run_pipeline(qtext[qid])
    row = {"query_id": qid, "query": qtext[qid]}
    for m in METHODS:
        if m == "Hybrid + Cross-Encoder" and RERANK_TOP_N != CE_CFG["rerank_top_n"]:
            row[m] = "bỏ qua (RERANK_TOP_N khác NB04)"
            continue
        demo_top = [eid for eid, _ in results[m][:VERIFY_TOP]]
        same = demo_top == saved_top[m].get(qid, [])
        row[m] = "khớp" if same else "KHÁC"
        if not same:
            mismatches.append((qid, m, demo_top, saved_top[m].get(qid, [])))
    row["latency_ms"] = round(sum(t.values()), 1)
    rows.append(row)
verify_df = pd.DataFrame(rows)
display(verify_df)
if mismatches:
    for qid, m, demo_top, saved in mismatches:
        print(f"\n{qid} · {m}\n  demo : {demo_top}\n  saved: {saved}")
    raise AssertionError(f"{len(mismatches)} trường hợp top {VERIFY_TOP} của demo khác run đã lưu. Kiểm tra RUN_MODE, "
                         "thiết bị/fp16 so với lúc chạy NB03/NB04 (cảnh báo ở mục 3), hoặc artifact đã bị tạo lại sau khi chạy 04.")
print(f"✅ Top {VERIFY_TOP} của demo trùng run đã lưu cho {len(verify_qids)} truy vấn × {len(METHODS)} cấu hình.")
'''),
        md('''
        ## 8. Giao diện Gradio
        Trên Colab: chạy ô dưới, mở link `*.gradio.live` (hoặc link local hiện trong output). Ô sẽ chạy liên tục cho tới khi bấm Stop.
        Khi chạy local (kiểm thử tự động), giao diện được khởi động rồi đóng ngay.
        '''),
        code(r'''
with gr.Blocks(title="DBpedia Entity Search") as demo:
    gr.Markdown("# DBpedia Entity Search\nSo sánh BM25, Dense, Hybrid RRF và RRF + Cross-Encoder "
                f"trên {N_DOCS:,} thực thể DBpedia. Truy vấn bằng **tiếng Anh**.")
    with gr.Row():
        query = gr.Textbox(label="Truy vấn", placeholder="e.g. films directed by Christopher Nolan", scale=4)
        top_k = gr.Slider(1, 20, value=10, step=1, label="Số kết quả", scale=1)
    btn = gr.Button("Tìm kiếm", variant="primary")
    gr.Examples(
        examples=["lilly allen parents", "ellis college", "concord steel",
                  "films directed by Christopher Nolan"],
        inputs=query,
    )
    latency_md = gr.Markdown()
    with gr.Tab("So sánh 4 phương pháp"):
        compare_df = gr.Dataframe(wrap=True)
    tabs = []
    for m in METHODS:
        with gr.Tab(m):
            tabs.append(gr.Dataframe(wrap=True))

    outputs = [latency_md, compare_df, *tabs]
    btn.click(search, [query, top_k], outputs)
    query.submit(search, [query, top_k], outputs)

# Thử hàm search một lần trước khi mở giao diện
_out = search(qtext[verify_qids[0]], 10)
if str(_out[0]).startswith("⚠️"):
    raise RuntimeError(_out[0])
print(_out[0])
display(_out[1].head())

if IN_COLAB:
    demo.queue().launch(share=LAUNCH_SHARE, debug=True)
else:
    demo.queue().launch(prevent_thread_lock=True)
    print("Giao diện local khởi động được:", demo.local_url)
    demo.close()
'''),
    ]
    return nb(cells, gpu=True)


BUILDERS = {
    "01_data_preparation.ipynb": build_01,
    "02_bm25_baseline.ipynb": build_02,
    "03_dense_retrieval.ipynb": build_03,
    "04_hybrid_reranking.ipynb": build_04,
    "05_evaluation_analysis.ipynb": build_05,
    "06_demo.ipynb": build_06,
}


def main(names=None):
    """names: danh sách file cần sinh (mặc định: tất cả). Ví dụ: python tools/build_notebooks.py 06_demo.ipynb
    Lưu ý: nbformat gán id ngẫu nhiên cho cell, nên sinh lại một notebook sẽ đổi id dù nội dung không đổi."""
    NB_DIR.mkdir(exist_ok=True)
    unknown = set(names or []) - set(BUILDERS)
    if unknown:
        raise SystemExit(f"Không có notebook: {sorted(unknown)}. Chọn trong {list(BUILDERS)}")
    for name, builder in BUILDERS.items():
        if names and name not in names:
            continue
        notebook = builder()
        nbformat.validate(notebook)
        nbformat.write(notebook, NB_DIR / name)
        print(f"wrote {name}: {len(notebook.cells)} cells")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
