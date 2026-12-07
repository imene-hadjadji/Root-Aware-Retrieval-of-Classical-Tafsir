# Root-Aware, Source-Diverse Retrieval of Classical Tafsīr

Code for the paper *"Root-Aware, Source-Diverse Retrieval of Classical Tafsīr: A Generation-Free Pipeline for Verbatim, Multi-Source Qur'anic Question Answering"* (submitted to *Connection Science*, Taylor & Francis).

The system retrieves verbatim passages from classical Qur'anic commentaries across several scholars, without generating or paraphrasing text, and ranks them so the answer set covers multiple commentators. The pipeline combines triliteral-root morphological grounding (from the Qur'anic Arabic Corpus), per-scholar hybrid lexical–semantic retrieval, and a scholar-identity-aware diversity re-ranker, evaluated against both a constructed pool and an independent cross-encoder judge.

## Repository contents (code)

```
NoteBook.ipynb              End-to-end pipeline (run from the repo root).
requirements.txt            Python dependencies.
scholar_coverage_stats.py   Per-query scholar-coverage statistics.
cross_pooling_cells.py      Fair-pooling / independent-judge helper.
tafsir_results_sheet.xlsx   Metric tables reported in the paper.
README.md  LICENSE  CITATION.cff
```

## Data (hosted on Zenodo)

The data files are too large for GitHub, so they are archived on Zenodo:

**https://doi.org/10.5281/zenodo.24907965**

The Zenodo record contains the input files the notebook reads:

- `qac_df.pkl` — Qur'anic Arabic Corpus dataframe (root index)
- `tafsir_data_ar.pkl`, `tafsir_data_en.pkl` — tafsīr corpora (3 scholars per language)
- `tafsir_metadata_ar.pkl`, `tafsir_metadata_en.pkl` — per-passage metadata
- `quranic_tafsir_retrieval_ar.csv`, `quranic_tafsir_retrieval_en.csv` — 150 queries + gold per language
- `doc_embs_ar_e5base.npy`, `doc_embs_en_e5base.npy` — cached mE5-base passage embeddings

The classical tafsīr texts are derived from the open-source Tafsir API (https://github.com/spa5k/tafsir_api); refer to that repository for the license of the original texts.

## Reproducing the results

1. Clone this repository.
2. Download the data files from the Zenodo record above and put them in a `data/` folder at the repo root.
3. Create a Python 3.9+ environment and `pip install -r requirements.txt`. For Arabic morphology, run `camel_data -i all` once.
4. Open `NoteBook.ipynb` from the repo root (so the relative `data/` paths resolve) and run the cells top to bottom.

`scholar_coverage_stats.py` reproduces the per-query scholar-coverage statistics in the supplementary material. Two optional cells need external files not included here (the Qur'an QA 2023 / QRCD benchmark and the BM25 baseline CSVs); the core pipeline runs without them.

## License

- Code: MIT License (see `LICENSE`).
- Data and benchmark (on Zenodo): Creative Commons Attribution 4.0 (CC BY 4.0).

## How to cite

Please cite both the paper and the Zenodo deposit:

- Hadjadji, I., Guerbai, Y., Refas, S., & Almutiq, M. Root-Aware, Source-Diverse Retrieval of Classical Tafsīr: A Generation-Free Pipeline for Verbatim, Multi-Source Qur'anic Question Answering. *Connection Science* (under review).
- Dataset / code archive: https://doi.org/10.5281/zenodo.24907965

## Contact

Corresponding author: M. Almutiq — matk@qu.edu.sa
