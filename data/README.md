# Data

Not committed (see `.gitignore`). `make data` downloads and verifies them:

| File | Source | License / terms |
|---|---|---|
| `raw/diabetic_data.csv`, `raw/IDS_mapping.csv` | [Diabetes 130-US hospitals for years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository (Strack et al., 2014) | CC BY 4.0 |
| `raw/ncctg_lung.csv` | `survival::cancer`, NCCTG advanced lung cancer (Loprinzi et al., 1994), via the Rdatasets mirror | as distributed with R's `survival` package |

SHA-256 checksums are pinned in `src/clinical_risk/data/download.py`; a mismatch aborts the run.
