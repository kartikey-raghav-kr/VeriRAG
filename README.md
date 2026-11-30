# VeriRAG — Evidence-grounded Document Assistant

VeriRAG is a lightweight research prototype for asking questions about **PDF and UTF-8 TXT documents**. It extracts page-level text, splits it into citation-preserving chunks, retrieves relevant evidence with local CPU embeddings, and asks a **Groq** model to answer using only retrieved passages. Answers retain canonical source citations; when no usable evidence is retrieved, VeriRAG returns deterministic **insufficient-evidence abstention**.

The current MVP uses **dense retrieval** in the Streamlit app. **BM25** and **hybrid reciprocal-rank-fusion (RRF) retrieval** are implemented separately as reproducible evaluation baselines; they are not a Streamlit retrieval-mode switch. No NLI or claim-level verification is part of the current MVP.

## Problem statement

General-purpose chat models can produce fluent answers without showing which document supports them. Researchers and other readers need answers tied back to exact pages and chunks, with a clear refusal when the supplied documents do not contain enough evidence. VeriRAG makes retrieval explicit and auditable while keeping its first version small enough for local CPU development.

## Project objectives

- Ingest PDFs and plain-text documents without changing citation metadata.
- Extract readable text page by page and preserve page boundaries during chunking.
- Build reproducible dense, lexical, and hybrid retrieval baselines.
- Retrieve a small, inspectable evidence set for each question.
- Generate concise answers only from retrieved evidence.
- Return canonical citations to document, filename, page, and chunk; never fabricate source IDs.
- Abstain clearly when no evidence is available.
- Provide a simple Streamlit interface and deterministic tests for a modest-memory CPU laptop.

## Key features (implemented)

- **PDF and TXT upload** in Streamlit, with multiple documents, duplicate prevention, a document library, and in-session reuse.
- **Page-level text extraction**:
  - PDF: `verirag.pdf_extractor.extract_pdf`, using PyMuPDF/PyMuPDF4LLM, **OCR disabled**.
  - TXT: `verirag.txt_extractor.extract_txt`, UTF-8 with BOM accepted, one logical page.
  - Extraction status, skipped pages, warnings, page counts, and extracted-text previews.
- **Citation-preserving chunking** with `verirag.chunking.fixed_size.chunk_page`.
  - BGE tokenizer `BAAI/bge-small-en-v1.5`.
  - **510 content tokens**, **50-token overlap**.
  - No chunks across page boundaries; `document_id`, `filename`, `page_number`, and `chunk_id` retained.
- **Local CPU BGE embeddings** with `BAAI/bge-small-en-v1.5`, **384-dimensional normalized vectors**, `device="cpu"`, batch size 8, and safe 512-token input checks. The app caches tokenizer/embedder resources with Streamlit `st.cache_resource`.
- **Dense retrieval** with `DenseRetriever`, cosine similarity, stable ordering, and **top-k = 5** in the app. A combined in-memory index is built once per processed-document collection and rebuilt when its fingerprints change.
- **BM25 baseline** `BM25Retriever` using `rank_bm25.BM25Okapi`, `k1=1.5`, `b=0.75`, case-insensitive Unicode `\w+` tokenization, no-match `[]`, and `k1`/`b` configurability.
- **Hybrid baseline** `HybridRetriever` combining dense and BM25 ranked lists with **Reciprocal Rank Fusion**, `score = sum(1 / (k + rank))`, 1-based ranks, `k=60`, raw-score independence, chunk-ID deduplication, deterministic tie-breaking, and top-k output.
- **Evidence-grounded answers** with `assemble_context` and `generate_answer`.
  - Citation-ready source IDs `S1`, `S2`, … in retained order.
  - Only source IDs present in context are accepted; canonical `SourceCitation` metadata is reconstructed locally.
  - Maximum five retained passages in the app; complete chunks are not individually truncated.
- **Groq-powered answers** through `GroqAnswerGenerator`, using an OpenAI-compatible Groq endpoint and structured JSON output.
- **Source citations and passage inspection** showing `source_id`, `document_id`, `filename`, `page_number`, `chunk_id`, and exact retrieved `ChunkRecord` text. No fabricated original-PDF page links are added.
- **Deterministic insufficient-evidence abstention**: `Insufficient evidence in the retrieved documents.` No generator/Groq call is made when there is no retained evidence; a Groq `insufficient_evidence` result is also accepted.
- **Real progress indicators** for text extraction, chunking, embedding batches, index construction, query embedding, retrieval, answer generation, completion, and failure.
- **Streamlit interface** `app.py`, including upload/processing, document library, Q&A, citations, native status/progress, and responsive styling with a faint **Raghuvanshi** watermark.
- **Reproducible retrieval evaluation** in `verirag.evaluation`, including Recall@1/3/5, MRR, macro-averaging, skipped unanswerable queries, JSON reports, and dense/BM25/hybrid CLI selection.
- **No Docker, database, additional web framework, live answer streaming, or NLI claim verifier.**

The older generic `verify_claims` / `ClaimVerifier` APIs still exist in `verirag.generation`, but claim-level verification is not connected to the Streamlit MVP or CLI. `verirag.generation.claims.extract_claims` likewise is not used by the app. The empty `verirag.generation.providers.nli` module is inactive and no NLI model or NLI requirement is used.

## Architecture

### Streamlit application path

```mermaid
flowchart TD
    U[User uploads PDF/TXT] --> X[Page-level extraction]
    X --> P[PageRecord]
    P --> C[chunk_page<br/>510 tokens, 50 overlap]
    C --> R[ChunkRecord<br/>document_id, filename, page, chunk_id]
    R --> B[BGETokenizer + BGEEmbedder<br/>CPU, 384-dimensional vectors]
    B --> I[Combined in-memory DenseRetriever<br/>session-cached; rebuild on fingerprint change]
    Q[Question] --> QE[BGE encode_query]
    QE --> I
    I --> K[Top 5 RetrievalResult]
    K --> A[assemble_context<br/>S1...S5, canonical citations]
    A --> G[GroqAnswerGenerator.from_env<br/>Groq structured answer]
    G --> V[generate_answer<br/>citation validation + abstention]
    V --> O[Answer + SourceCitation]
    O --> UI[Streamlit answer + expandable citation/passage]
    A --> V
```

Groq receives the question and selected retrieved passages. BGE model execution and document/index construction are local; **answer generation is not fully local**. See [Privacy and external API use](#privacy-and-external-api-use).

### Retrieval evaluation path

```mermaid
flowchart LR
    D[Frozen 50-chunk corpus + manually labelled queries] --> E[RetrievalEvaluator]
    Q[Question] --> ENC[Query encoder]
    ENC --> R1[Dense BGE]
    ENC --> R2[BM25]
    ENC --> R3[Hybrid RRF]
    R1 --> M[Recall@1 / Recall@3 / Recall@5 / MRR]
    R2 --> M
    R3 --> M
    M --> J[evaluation_report.json]
```

The app’s document-processing path and the frozen evaluation corpus are separate. See `data/evaluation/README.md`.

## Repository structure

```text
VeriRAG/
├── app.py                         # Streamlit MVP entry point
├── README.md                      # Project overview, setup, usage, evaluation
├── Development_log.txt            # Chronological implementation/validation log
├── requirements-core.txt          # CPU runtime: PyTorch + extraction + BGE
├── requirements-web.txt           # Streamlit==1.67.0
├── requirements-generation.txt    # Groq/OpenAI client + python-dotenv
├── requirements-bm25.txt          # rank-bm25==0.2.2
├── requirements-dev.txt           # pytest==9.2.0 for tests
├── .env.example                   # GROQ_API_KEY placeholder only; no secrets
├── .python-version                # 3.12.16
├── data/
│   └── evaluation/
│       ├── retrieval_v1.json      # 20 manually labelled queries
│       ├── corpus/chunks.jsonl    # Frozen 50-chunk evaluation corpus
│       └── README.md              # Benchmark provenance and methodology
├── tests/                         # Unit, integration, CLI, and evaluation tests
└── verirag/
    ├── schemas.py                 # PageRecord, ChunkRecord, EmbeddingRecord
    ├── pdf_extractor.py           # PDF extraction; OCR disabled
    ├── txt_extractor.py           # UTF-8 TXT extraction
    ├── cli.py                     # Existing interactive PDF/TXT + Groq CLI
    ├── chunking/fixed_size.py     # Fixed-size token chunking
    ├── embeddings/
    │   ├── tokenizer.py           # BGETokenizer
    │   └── bge.py                 # BGEEmbedder; CPU BGE-small
    ├── retrieval/
    │   ├── dense.py               # Cosine DenseRetriever
    │   ├── bm25.py                # BM25Okapi baseline
    │   ├── hybrid.py              # Reciprocal Rank Fusion
    │   └── schemas.py             # RetrievalResult
    ├── generation/
    │   ├── context.py             # AssembledContext + canonical citations
    │   ├── answering.py           # generate_answer + abstention
    │   ├── schemas.py             # Answer/AnswerCandidate/SourceCitation
    │   ├── claims.py              # Optional standalone claim extraction; not MVP
    │   ├── verification.py        # Generic verify_claims API; not MVP
    │   └── providers/
    │       ├── groq.py            # GroqAnswerGenerator
    │       └── nli.py             # Inactive; no NLI implementation
    └── evaluation/
        ├── cli.py                 # dense|bm25|hybrid evaluation CLI
        ├── dataset.py             # dataset/corpus loading
        ├── runner.py              # RetrievalEvaluator
        ├── metrics.py             # Recall@K + MRR
        └── schemas.py             # Evaluation schemas
```

Generated artifacts such as `.tmp/evaluation_reports/`, caches, and `.venv/` are not source. `.tmp/` is gitignored.

## Hardware and software requirements

### Supported environment

- **Python 3.12**; repository `.python-version` is `3.12.16`.
- Linux/Ubuntu instructions are provided. The application itself does not require Docker.
- **CPU-only execution is supported. No CUDA GPU is required.** BGE is explicitly constructed with `device="cpu"`. No CUDA assumption should be made.
- **Modest-memory CPU target**, suitable for lightweight local development; no numeric minimum RAM, VRAM, disk, or latency guarantee has been benchmarked. Exact usage depends on document size/count, token lengths, installed PyTorch build, and corpus size.
- `BAAI/bge-small-en-v1.5` requires a Hugging Face model download on first use if not already cached; subsequent runs can reuse the cache. BGE is small (384-dimensional output), app embedding batch size is 8, and app top-k is 5, but this is not a promise of a particular memory footprint.
- Internet access is needed once for model download unless models are pre-cached. **Groq answer generation requires network access to Groq and a valid `GROQ_API_KEY`.**
- No NLI model is downloaded.

### Dependency files actually present

- `requirements-core.txt`: complete pinned **core runtime** dependencies for Python 3.12:
  `numpy==2.5.5`, `pydantic==2.14.4`, `pymupdf==2.1`, `pymupdf4llm==2.1`, `sentence-transformers==6.3.0`, `torch==2.15.0+cpu`, `transformers==5.24.1`.
  It adds `--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU PyTorch wheel. It includes no CUDA/NVIDIA package.
- `requirements-web.txt`: `streamlit==1.67.0`.
- `requirements-generation.txt`: `openai==3.60.0`, `python-dotenv==1.2.4`.
- `requirements-bm25.txt`: `rank-bm25==0.2.2`.
- `requirements-dev.txt`: `pytest==9.2.0`, separate from runtime.
- Only direct dependencies are pinned; transitive packages are resolved by pip. No `pyproject.toml`, root `requirements.txt`, or full transitive lock is present. Current working versions were checked with `python -m pip check`, but clean-Ubuntu/Python-3.12 reproducibility should be rechecked when publishing.

**`rank-bm25` is separate for BM25/hybrid evaluation/full tests; the dense Streamlit app itself does not import `rank_bm25`.** `openai`, `python-dotenv`, `streamlit`, and `pytest` are separate from core. No NLI model or NLI package is required. Hugging Face BGE model weights are not pip requirements and are downloaded/cached separately at first model use unless pre-provisioned.

## Beginner-friendly Ubuntu setup

### 1. Clone and enter the project

The repository is available at https://github.com/kartikey-raghav-kr/VeriRAG.

```bash
git clone https://github.com/kartikey-raghav-kr/VeriRAG.git
cd VeriRAG
```



### 2. Create a Python 3.12 virtual environment

On Ubuntu, install/select Python 3.12 first using your normal system package/version manager. Then, from project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python --version
```

Do **not** use `sudo pip`. Keep secrets outside Git. `.gitignore` excludes `.env`, `.venv/`, caches, and `.tmp/`.

### 3. Install dependencies in a clear order

With `.venv` activated, from project root, first ensure pip can reach package indexes/network or has a pre-populated cache. **Do not upgrade existing packages; all pins below are exact.**

**Order: CPU PyTorch first → core → web → Groq generation → BM25 evaluation → development tests.**

```bash
# 1. CPU-only PyTorch (no CUDA/NVIDIA packages).
python -m pip install torch==2.15.0+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu

# 2. Core extraction, validation, NumPy, BGE/sentence-transformers dependencies.
python -m pip install -r requirements-core.txt

# 3. Streamlit MVP.
python -m pip install -r requirements-web.txt

# 4. Groq-compatible OpenAI client + .env loading.
python -m pip install -r requirements-generation.txt

# 5. BM25 + hybrid retrieval evaluation (and full test suite).
python -m pip install -r requirements-bm25.txt
```

A **complete application + evaluation** environment can combine steps 2–5 in one pip invocation after step 1:

```bash
python -m pip install \
  -r requirements-core.txt \
  -r requirements-web.txt \
  -r requirements-generation.txt \
  -r requirements-bm25.txt
```

`requirements-core.txt` itself also has the CPU extra index; explicit step 1 is useful on a clean machine. Exact `torch==2.15.0+cpu` needs the PyTorch CPU wheel index or cache. **No `nvidia-*`, CUDA, `torch-cuda`, or GPU package is installed.** A CPU-only `torch` build does not require CUDA; current app code explicitly uses `device="cpu"`.

For tests, install separately **after runtime requirements**:

```bash
python -m pip install -r requirements-dev.txt
```

Then verify without changing packages:

```bash
python -m pip check
python -m pip show torch sentence-transformers transformers tokenizers numpy pydantic pymupdf pymupdf4llm streamlit openai python-dotenv rank-bm25 pytest
```

No `sudo pip`. Keep secrets outside Git. `.gitignore` excludes `.env`, `.venv/`, caches, and `.tmp/`.

### 4. Configure Groq safely

Copy the placeholder file; do not commit `.env` or any API key.

```bash
cp .env.example .env
```

Edit `.env` and replace only the placeholder value:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Use a real secret privately in `.env`; never paste it into source, tests, README, logs, or commits. `GroqAnswerGenerator.from_env()` uses `python-dotenv`, reads `GROQ_API_KEY`, and uses Groq base URL `https://api.groq.com/openai/v1`. `GROQ_API_KEY` is not needed to import modules or run offline retrieval unit tests, but it is required for real Groq answers.

### 5. Launch the Streamlit app

From project root with `.venv` active:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Upload PDF/TXT, click **Process Documents**, then ask a question. On first BGE use, wait for the Hugging Face model download/cache if it is not already available.

#### Existing CLI alternative

The pre-existing interactive CLI is separate from `app.py`:

```bash
python -m verirag.cli /path/to/document.pdf
# or
python -m verirag.cli /path/to/document.txt
```

It also uses BGE retrieval and Groq; `GROQ_API_KEY` must be configured.

## Run tests

From project root with `.venv` active and no live Groq key needed for the test suite:

```bash
python -m pytest -q
```

Focused examples:

```bash
python -m pytest -q tests/test_pipeline_integration.py
python -m pytest -q tests/test_streamlit_app.py
python -m pytest -q tests/test_bge_tokenizer.py tests/test_bge_embedder.py tests/test_bge_chunking.py
python -m pytest -q tests/test_dense_retrieval.py tests/test_bm25.py tests/test_hybrid.py
python -m pytest -q tests/test_context_assembly.py tests/test_answering.py tests/test_groq_provider.py
python -m pytest -q tests/test_evaluation_runner.py tests/test_evaluation_metrics.py tests/test_evaluation_cli.py
```

The current recorded full-suite result is **419 passed**. Most tests use fake tokenizers/embedders/retrievers/generators and fake API clients; no live Groq request is required. A few tokenizer tests exercise `BGETokenizer`; use an existing cache in offline test environments. No NLI claim-verification test is part of the MVP. `git diff --check` can check whitespace without changing files.

## Retrieval evaluation

### Benchmark

`data/evaluation/retrieval_v1.json`, version **1.0**, dataset ID **`verirag_retrieval_v1`**, uses a frozen **50-chunk** corpus in `data/evaluation/corpus/chunks.jsonl` extracted from two PDFs. The corpus uses BGE tokenizer `BAAI/bge-small-en-v1.5`, **510 content tokens**, **50 overlap**, no cross-page chunks, stable IDs `{document_id}_p{page_number}_c{chunk_number}`, and preserves original `ChunkRecord` text. See `data/evaluation/README.md` for provenance, SHA-256 hashes, label review notes, and exactly 22 original pages across the two source PDFs (4 + 18).

There are **20 queries**:

- **18 answerable**, **2 unanswerable**;
- `direct`: 8;
- `conceptual`: 7;
- `multi_passage`: 3;
- `unanswerable`: 2.

**Gold labels are binary and manually assigned by reading actual chunks.** A gold chunk is included only if needed for a complete answer; multi-passage questions require combining chunks. No LLM, embedding similarity, generated answer, or synthetic relevance label creates ground truth. Unanswerable queries have no gold evidence and are **not scored as retrieval misses**. The benchmark is independent of Groq and does not evaluate generated answer quality or citation correctness.

### Method and metrics

`RetrievalEvaluator` uses identical queries, corpus, gold labels, and `k_values=(1,3,5)` for dense, BM25, and hybrid. It retrieves `top_k=max_k=5`, rejects duplicate returned chunk IDs, and scores `relevant_chunk_ids`. Unanswerable queries are marked `skipped_unanswerable`, not encoded/retrieved, and excluded from averages.

- **Recall@K**: `(# relevant chunk IDs in top K) / (# relevant chunk IDs in gold)`, for K=1,3,5. Multi-passage recall can therefore require all gold chunks.
- **MRR**: `1 / rank of first relevant chunk`, or `0` if no relevant chunk appears; macro-averaged over queries.
- **Macro-average**: every answerable query contributes equally, independent of gold-set size. **18 evaluated + 2 skipped = 20**. Reports include `recall@1`, `recall@3`, `recall@5`, `mrr`, `evaluated_queries`, `skipped_queries`, per-query ranked IDs/metrics, dataset/version, and model name.
- **Dense**: `DenseRetriever`, `BAAI/bge-small-en-v1.5`, normalized 384-d embeddings, cosine similarity; corpus embeddings generated once; stable ordering. Current app uses this dense baseline.
- **BM25**: `BM25Okapi`; `k1=1.5`, `b=0.75`; lowercase `\w+`; no query/no-match returns `[]`; deterministic score/index ordering; matched-term requirement; `k=...` not a Groq setting.
- **Hybrid**: same dense + BM25 results; `HybridQuery(query_text, query_vector)`; RRF `1/(k + rank)`, `k=60`, rank 1; raw scores ignored; `chunk_id` dedup; `chunk_id` tie-break; `top_k`; no answer-generation reranking.

### Reproduce evaluation

Requires `requirements-bm25.txt`, `requirements-generation.txt` for a complete environment, the listed core dependencies, a compatible CPU BGE installation/cache, and repository paths. **No Groq call is made by retrieval evaluation.** `.tmp/evaluation_reports` is generated output and gitignored. `data/evaluation/corpus/chunks.jsonl` is the actual default corpus in this repository.

```bash
# Dense
python -m verirag.evaluation.cli \
  --dataset-path data/evaluation/retrieval_v1.json \
  --corpus-path data/evaluation/corpus/chunks.jsonl \
  --retriever dense \
  --output-path .tmp/evaluation_reports/dense

# BM25
python -m verirag.evaluation.cli \
  --dataset-path data/evaluation/retrieval_v1.json \
  --corpus-path data/evaluation/corpus/chunks.jsonl \
  --retriever bm25 \
  --output-path .tmp/evaluation_reports/bm25

# Hybrid dense + BM25 with RRF
python -m verirag.evaluation.cli \
  --dataset-path data/evaluation/retrieval_v1.json \
  --corpus-path data/evaluation/corpus/chunks.jsonl \
  --retriever hybrid \
  --output-path .tmp/evaluation_reports/hybrid
```

Defaults are `data/evaluation/retrieval_v1.json`, `data/evaluation/corpus/chunks.jsonl`, `.tmp/evaluation_reports/`, `dense`, and `k_values=(1,3,5)`. Each run writes `evaluation_report.json` in its output directory and prints Recall@1/3/5, MRR, counts, and report path. BM25-only does not construct BGE. `python -m verirag.evaluation.cli --help` lists actual options.

### Existing recorded results

Numbers below are copied unchanged from the existing generated `evaluation_report.json` files (rounded only for table readability; full precision remains in source reports). `model_name` values are `BAAI/bge-small-en-v1.5`, `BM25Okapi`, and `HybridRRF`. `dataset_version` is `1.0`; `k_values=[1,3,5]`; `evaluated_queries=18`; `skipped_queries=2`. The generated files are currently under ignored `.tmp/evaluation_reports/`; no benchmark number is altered here.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| Dense BGE | 0.462963 | 0.740741 | 0.851852 | 0.781481 |
| BM25Okapi | 0.490741 | 0.611111 | 0.685185 | 0.705556 |
| Hybrid RRF (k=60) | 0.453704 | 0.583333 | 0.824074 | 0.730556 |

CLI summaries print four decimal places; JSON stores full precision. These are small-manual-benchmark retrieval results only, **not claims about real-world accuracy, answer correctness, hallucination rate, or production performance**. Re-run commands and inspect `Development_log.txt` and `data/evaluation/README.md` for validation history.

## Limitations

Implemented MVP limitations:

- **Not a guarantee of factual correctness.** Retrieved evidence can be incomplete, contradictory, irrelevant, or badly chunked; Groq can still misread it. No NLI/claim-level verifier checks answer claims.
- **Citations support inspection, not proof.** Citation validity is checked structurally against context; exact source IDs/pages/chunks are retained, but original-PDF deep links, human review, and semantic entailment are not added.
- **Abstention is conservative but not semantic.** Deterministic abstention occurs with no retained evidence; `insufficient_evidence` can be returned by Groq. Unanswerable questions can still receive unrelated retrieved passages; no calibrated evidence threshold or claim verification is applied.
- **OCR is disabled.** Scanned/image-only PDF pages and image content are skipped; pages without extractable text are recorded; no OCR, table-image understanding, charts, embedded images, or layout guarantees. PDF parsing quality depends on source PDF. Skipped-page warnings should be inspected.
- **TXT is UTF-8**, with UTF-8 BOM accepted; invalid UTF-8 rejected; empty/whitespace-only TXT rejected. Other encodings are not automatically transcoded.
- **Chunking is approximate token-based fixed-size splitting.** Page boundaries are preserved; relevant facts can be split across chunks; `510/50` can affect retrieval. `chunk_id` stability assumes stable extraction/tokenization. Sentence-level claim extraction, when used standalone, is approximate and not atomic-fact guarantee.
- **Dense app retrieval only.** BM25/hybrid are evaluation baselines, not currently exposed in app UI; no reranker, semantic retrieval ensemble in app, query rewriting, conversation history, or persistent vector DB.
- **Embedding safeguards do not prove model correctness.** BGE 512-token checks and no-silent-truncation behavior protect input length; embedding quality, tokenizer re-tokenization, and Groq model behavior remain limits.
- **Session-only storage.** `st.session_state` retains processed documents/index for current session; no cross-session persistence, account system, database, durable audit trail, or original-file retention. Combined index is in memory.
- **Scalability is modest.** All chunks/embeddings for uploaded documents are held in process memory; CPU embedding/query latency grows with documents/tokens; no batching queue, large-corpus index, distributed processing, or RAM minimum is promised. Very large documents can increase memory use.
- **Groq dependency and privacy.** Requires `GROQ_API_KEY`, network, model availability, and API quota; provider errors can prevent answers. Retrieval quality does not remove API/cost/model limits. No claim verification.
- **No claim-level NLI verification.** Optional claim verification has been removed from MVP; no `cross-encoder/nli-deberta-v3-small`, `CrossEncoderNLIModel`, `NLIClaimVerifier`, or `--verify-claims` is loaded. Generic `verify_claims` exists but is not active.
- **No OCR/Docker/database/extra model.** `.env` must not be committed; tests use fakes and no live Groq requests.

## Future improvements (planned, not implemented)

- Complete clean-environment dependency pinning and a single reproducible requirements/lock file. The repository currently has no license; reuse and redistribution permissions are therefore not granted by an open-source license.
- Optional BM25/hybrid app switching and reranking without changing retrieval baselines; preserve current dense path.
- Optional OCR, scanned-page handling, richer PDF/table parsing, layout review, and safe PDF page links.
- Persistent optional storage/indexing if needed; larger-corpus/CPU memory optimization; conversation history and citation review UI.
- Answer-quality evaluation (answer correctness, citation precision/recall, faithfulness) separate from retrieval benchmarks.
- Optional claim verification would need explicit re-enablement and design; **no NLI verifier is active now**.
- Richer source display, exportable answer reports, accessibility/i18n improvements, deployment packaging, monitoring, rate-limit handling, and secure key management.
- Public release hardening after README command verification, dependency reproducibility, and final test/security review.

## Privacy and external API use

VeriRAG does **not** claim all processing is local.

- PDF/TXT extraction, page storage, chunking, BGE tokenization/embedding, in-memory indexing, retrieval, citation construction, and abstention happen locally in your Python process.
- BGE `BAAI/bge-small-en-v1.5` may be downloaded from Hugging Face on first use; after caching, model inference is local CPU. No document text is intentionally uploaded to Hugging Face by VeriRAG, but follow Hugging Face/network environment policy.
- **Answer generation sends the user question and relevant retrieved document passages to Groq** through `GroqAnswerGenerator` at `https://api.groq.com/openai/v1`. Locally constructed citation metadata (`source_id`, filename, page, `chunk_id`) in rendered context is sent as part of prompt construction; `document_id` is retained locally and is not relied upon as a citation ID. Groq receives no more than the selected top-five passages in the app, but any retrieved sensitive text in those passages leaves your machine to Groq.
- `GROQ_API_KEY` authenticates your Groq account. It is read from `.env`/environment and must never be committed, displayed, logged, or shared. `.env.example` contains only `GROQ_API_KEY=your_groq_api_key_here`. `.gitignore` excludes `.env`; error output is sanitized in app boundaries, but users should not paste secrets into questions/documents.
- Review Groq’s privacy/terms and data-processing settings, and do not upload confidential/private documents unless permitted. **Do not upload sensitive documents when using hosted Groq.** Retrieval-only evaluation does not call Groq.
- No NLI model, extra answer-verification service, database, Docker service, or other external verification API is used.

## Development notes

- `Development_log.txt` records implementation choices, validation, limitations, and the removal of optional claim-level NLI verification.
- `app.py` is the Streamlit entry point; `verirag/cli.py` is a separate pre-existing CLI.
- Existing backend schemas/public interfaces were preserved unless feature removal required cleanup; this README does not modify application code, dependencies, tests, UI, or retrieval behavior.
