# Data Availability — statement and upload steps

## What to enter in the submission system (the "Data Availability" field, max 100 characters)

Paste the Zenodo DOI once the deposit is published:

    https://doi.org/10.5281/zenodo.XXXXXXXX

(39 characters including the real number — well under the 100-character limit.)

## Data Availability Statement for the manuscript

**Author-details (non-anonymous) version** — replace the current statement with:

> The code, the 300-query bilingual benchmark, and the evaluation materials supporting this study are openly available on Zenodo at https://doi.org/10.5281/zenodo.XXXXXXXX. The underlying classical tafsīr texts are derived from the open-source Tafsir API repository (https://github.com/spa5k/tafsir_api); this release provides the derived data and processing code, with pointers to the original source.

**Anonymous version** — keep it identity-free; the editor already has the DOI from the submission field:

> The code, benchmark, and evaluation materials supporting this study are deposited in a public repository; the link is withheld here for anonymous review and will be provided in the non-anonymous version.

## Upload steps (for the corresponding author)

1. Sign in at https://zenodo.org (ORCID or email).
2. New upload → drag in the project files **plus** the four files from this folder: `README.md`, `LICENSE`, `CITATION.cff`, `.zenodo.json`.
3. The form fields are pre-filled by `.zenodo.json` (title, authors, affiliations, keywords, description, license = CC BY 4.0). Check them.
4. Set **Upload type = Software** (or Dataset), **Access = Open**.
5. Optional: under "Related/alternate identifiers", add the paper as *"is supplement to"* once it has a DOI.
6. If you prefer not to make it public during review, choose **Embargoed** with the publication date — Zenodo still issues the DOI now.
7. Publish → copy the DOI → paste it in the submission field and into the manuscript statement above.

## Before making the raw texts public

The code, the 300 queries, and the results are yours to release. For the raw tafsīr texts, confirm the Tafsir API repository's license allows redistribution; if in doubt, deposit the derived data and code only and point to the source repository for the originals.
