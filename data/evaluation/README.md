# VeriRAG Retrieval Benchmark v1

## Purpose

`retrieval_v1.json` is a small, manually curated benchmark for evaluating dense
retrieval in VeriRAG. It contains 20 questions whose answers are labelled
against a frozen corpus of 50 chunks extracted from two PDFs.

The benchmark is intentionally independent of any LLM API and of embedding
similarity. Every relevance label was assigned by reading the actual chunk text.

## Files

| Path | Description |
|---|---|
| `data/evaluation/retrieval_v1.json` | The benchmark: corpus provenance and 20 labelled queries |
| `data/evaluation/README.md` | This document |
| `data/evaluation/corpus/chunks.jsonl` | Canonical committed corpus snapshot (50 chunks) |

The canonical corpus chunk texts are committed at
`data/evaluation/corpus/chunks.jsonl`. The benchmark JSON embeds the provenance
needed to identify the corpus (document IDs, filenames, page and chunk counts,
chunking settings, and source SHA-256 hashes). Older local working snapshots
under `.tmp/evaluation_corpus/` and generated artifacts under `.tmp/` are
gitignored and are **not** canonical; no promotion step is required on another
machine. Historical source provenance above remains unchanged.

## Corpus provenance

| document_id | filename | pages | chunks | SHA-256 |
|---|---|---|---|---|
| `verirag_pdf_test` | `verirag_pdf_test.pdf` | 4 | 11 | `633d9fb686cc13e1fb489f3ee4207e8657ef1942af70c93d7384c29ca8120471` |
| `verirag_pdf_test_2` | `verirag_pdf_test_2.pdf` | 18 | 39 | `0264954b5e496c45335f696b1c8e77315a5ed38b190c3bd246d9bf84b0ea30bd` |

Chunking configuration:

- Tokenizer: `BAAI/bge-small-en-v1.5`
- Chunk size: 510 content tokens
- Overlap: 50 tokens
- Chunks never cross page boundaries
- Total chunks: 50

Chunk IDs follow the existing pipeline convention
`{document_id}_p{page_number}_c{chunk_number}`, for example
`verirag_pdf_test_2_p5_c1`.

## JSON structure

```json
{
  "dataset_id": "verirag_retrieval_v1",
  "version": "1.0",
  "description": "...",
  "corpus_manifest": {
    "total_chunks": 50,
    "chunking": {"tokenizer": "...", "chunk_size": 510, "overlap": 50},
    "documents": [
      {
        "document_id": "...",
        "filename": "...",
        "pages": 0,
        "chunks": 0,
        "sha256": "..."
      }
    ]
  },
  "queries": [
    {
      "query_id": "q01",
      "question": "...",
      "category": "direct",
      "relevant_chunk_ids": ["..."],
      "is_answerable": true
    }
  ]
}
```

## Question categories and counts

| Category | Count | Query IDs |
|---|---|---|
| `direct` | 8 | q01–q08 |
| `conceptual` | 7 | q09–q15 |
| `multi_passage` | 3 | q16–q18 |
| `unanswerable` | 2 | q19–q20 |
| **Total** | **20** | |

- **Direct** questions ask for a fact stated in one or two passages.
- **Conceptual** questions ask for a rationale, definition, or explanation.
- **Multi-passage** questions require combining evidence from more than one
  chunk to give a complete answer.
- **Unanswerable** questions ask for information that the corpus does not
  contain.

## Gold relevance labels

Relevance is **binary**. A chunk is listed in `relevant_chunk_ids` only when it
contains information needed to answer the question.

- A gold set should contain every chunk required for a complete answer, not
  every chunk that merely mentions a related term.
- A chunk may be a valid gold chunk even if it is not the only place the
  information appears.
- Redundant labels were removed only where the remaining labels still covered
  the answer.
- Multi-passage gold sets must genuinely require more than one chunk.
- Labels were assigned manually by reading `inventory.md`; no LLM or embedding
  similarity was used.

## Unanswerable queries

An unanswerable query has:

- `"category": "unanswerable"`
- `"relevant_chunk_ids": []`
- `"is_answerable": false`

The empty list means there is no gold evidence in the corpus. A future
evaluator must not treat an empty gold set as a retrieval miss; it should
report unanswerable queries separately from the answerable Recall@K and MRR
averages.

## Label review notes

These notes record the outcome of the manual review of the proposed labels.

- **q05 — independent corroboration added.** `verirag_pdf_test_2_p4_c1`
  states "after these exclusions, we retained 3,116 participants", and
  `verirag_pdf_test_2_p6_c1` independently states that the total number of
  included patients was 3116. The original `p4_c1` label was incomplete, not
  entirely wrong.
- **q14 — partially supported.** `verirag_pdf_test_2_p9_c1` states that
  balanced accuracy is "a better metric for a rare event like crc", but it does
  not explain the mechanism (for example, that it averages sensitivity and
  specificity). The label is the only relevant chunk, so it was kept; the
  question is answerable only at the level of the article's assertion.
- **q15 — reclassified as conceptual; completing chunk added.**
  `verirag_pdf_test_2_p5_c1` describes the 70/30 train-test split and begins
  the bag-imputation explanation; `verirag_pdf_test_2_p5_c2` completes it. The
  original `p5_c1` label was incomplete, not entirely wrong. The query was
  reclassified from `multi_passage` to `conceptual`.
- **q16 — gold set completed.** `verirag_pdf_test_2_p1_c3` gives the
  neural-network AUC of 0.75 against the reference AUC of 0.43, and
  `verirag_pdf_test_2_p9_c1` gives the neural-network (0.75) and
  gradient-boosting (0.76) AUCs and notes that the reference model had the
  lowest discriminative ability. Neither chunk names the best model.
  `verirag_pdf_test_2_p9_c2` explicitly names "the neural network for crc" as
  one of the best-performing models, so it was added to the gold set. Final gold
  set: `p1_c3`, `p9_c1`, and `p9_c2`.
- **q19 and q20 — absence verified.** The corpus contains no GPU, CUDA,
  hardware, or compute-infrastructure mention, and no salary, compensation, or
  wage information. Table 1 contains zip-code income brackets for study
  participants, which is unrelated to a researcher's salary.

## Adding future questions safely

1. **Freeze the corpus first.** Do not re-extract or re-chunk existing
   documents, because chunk IDs and text would change and invalidate labels.
2. **Read the full chunk text** in `inventory.md`, not just a preview.
3. **Verify the chunk ID exists** in `chunks.jsonl` before using it.
4. **Label manually.** Do not use an LLM or embedding similarity to create
   relevance labels.
5. **Keep gold sets small and complete.** Prefer one to three chunks. Add a
   chunk only if it contributes evidence needed for the answer.
6. **Remove redundancy only when coverage remains.** If removing a chunk would
   drop part of the answer, keep it.
7. **Represent unanswerable questions with an empty list** and
   `"is_answerable": false`.
8. **Preserve category balance.** Update the counts table when adding queries.
9. **Never reuse or renumber existing query IDs.** Add new IDs and bump
   `version` when labels change.
10. **Re-run the validation checks** after every edit: unique query IDs, valid
    chunk IDs, category counts, answerable/unanswerable consistency, and no
    duplicate gold IDs within a query.
