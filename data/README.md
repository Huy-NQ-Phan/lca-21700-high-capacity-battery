# Data

- `inputs/` — all model inputs (YAML). External values are cited inline and listed under `citations:` at the end of
  each file; ASSUMPTION marks a value chosen by the authors.
- `processed/` — processed third-party data used by the model (licences in the top-level README.md).
  `wildfeuer_calendar_cu_loss.csv` = `wildfeuer_calendar_cu.csv` (scripts/process_wildfeuer_cu.py) plus two columns
  made by scripts/process_wildfeuer.py: `days` = check-up number x `Total Time in days` / (`Total # CU` - 1) from
  `raw/wildfeuer2023/calendar_cells.csv`, and `loss` = 1 - `cap2_Ah` / `cap2_Ah` at check-up 0 of the same cell.
- `raw/digitised/` — values digitised from published figures and the Molicel M65A datasheet (cycle-life curve); the first lines of each
  file name the source.
- `raw/cwa/` — hourly station data of the Central Weather Administration (CWA), Taiwan, Open Government Data License v1.0.
- `raw/Stroebl/experiments_meta.csv`, `raw/wildfeuer2023/calendar_cells.csv` — small tables of the Stroebl et al. (2024)
  and Wildfeuer et al. (2023) datasets (CC BY 4.0) read by the scripts.
- `raw/calendar_test/` — template for a calendar-ageing test (not used for the paper results).
- `fetch_manifest.csv` — raw third-party files (not included) with size, MD5 and SHA-256; see `scripts/fetch_data.py`.
