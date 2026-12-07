# Root-Aware, Source-Diverse Retrieval of Classical Tafsīr — Code and Benchmark

This repository holds the code, the bilingual benchmark, and the evaluation materials for the paper *"Root-Aware, Source-Diverse Retrieval of Classical Tafsīr: A Generation-Free Pipeline for Verbatim, Multi-Source Qur'anic Question Answering"* (submitted to *Connection Science*, Taylor & Francis).

The system retrieves verbatim passages from classical Qur'anic commentaries across several scholars, without generating or paraphrasing text, and ranks them so that the answer set covers multiple commentators. The pipeline combines triliteral-root morphological grounding (from the Qur'anic Arabic Corpus), per-scholar hybrid lexical–semantic retrieval, and a scholar-identity-aware diversity re-ranker, evaluated against both a constructed pool and an independent cross-encoder judge.

## Contents

```
NoteBook.ipynb              End-to-end pipeline (run from this folder).
requirements.txt            Python dependencies.
data/                       All input data the notebook reads:
  ├── qac_df.pkl              Qur'anic Arabic Corpus dataframe (root index)
  ├── tafsir_data_ar.pkl      Arabic tafsir corpora (3 scholars)
  ├── tafsir_data_en.pkl      English tafsir corpora (3 scholars)
  ├── tafsir_metadata_ar.pkl  per-passage metadata (Arabic)
  ├── tafsir_metadata_en.pkl  per-passage metadata (English)
  ├── quranic_tafsir_retrieval_ar.csv   150 Arabic queries + gold
  ├── quranic_tafsir_retrieval_en.csv   150 English queries + gold
  ├── doc_embs_ar_e5base.npy  cached mE5-base passage embeddings (Arabic)
  └── doc_embs_en_e5base.npy  cached mE5-base passage embeddings (English)
eval/scholar_coverage_stats.py   Per-query scholar-coverage statistics.
code/cross_pooling_cells.py      Fair-pooling / independent-judge helper.
results/tafsir_results_sheet.xlsx  Metric tables reported in the paper.
README.md  LICENSE  CITATION.cff  .zenodo.json
```

## Data sources and licensing

The classical tafsīr texts are derived from the open-source **Tafsir API** repository (https://github.com/spa5k/tafsir_api). This release includes our **derived data** (verse-aligned passages, metadata, embeddings) and all processing code; for the original source texts, refer to that repository and its license. Verify the upstream license before any further redistribution of the raw texts.

- **Code:** MIT License (see `LICENSE`).
- **Data and benchmark:** Creative Commons Attribution 4.0 (CC BY 4.0).

## Reproducing the results

1. Create a Python environment (3.9+) and `pip install -r requirements.txt`. For Arabic morphology, run `camel_data -i all` once.
2. Open `NoteBook.ipynb` from this folder (so the relative `data/` paths resolve) and run the cells top to bottom.
3. `eval/scholar_coverage_stats.py` reproduces the per-query scholar-coverage statistics reported in the supplementary material.

Two optional cells need external files not shipped here: the out-of-distribution cell (Qur'an QA 2023 / QRCD benchmark — see its own source) and the "fair BM25" cells (`results_bm25_baseline_ar.csv`, `results_bm25_baseline.csv`). The core pipeline runs without them.

## How to cite

Please cite both the paper and this deposit:

- Hadjadji, I., Guerbai, Y., Refas, S., & Almutiq, M. Root-Aware, Source-Diverse Retrieval of Classical Tafsīr: A Generation-Free Pipeline for Verbatim, Multi-Source Qur'anic Question Answering. *Connection Science* (under review).
- This deposit: see `CITATION.cff` and the Zenodo DOI.

## Contact

Corresponding author: M. Almutiq — matk@qu.edu.sa
