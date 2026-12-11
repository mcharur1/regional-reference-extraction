# Which Regions Do Legislators Talk About? Extracting Places and Institutions from Parliamentary Speeches with an LLM Pipeline
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white)
![Google Geocoding](https://img.shields.io/badge/Google_Geocoding-4285F4?style=flat-square&logo=googlemaps&logoColor=white)
![Dropbox](https://img.shields.io/badge/Dropbox-0061FF?style=flat-square&logo=dropbox&logoColor=white)
![R](https://img.shields.io/badge/R_.rds-276DC3?style=flat-square&logo=r&logoColor=white)

## 1. What this is

Production pipeline for a multi-country study: how often do members of parliament mention their own state, province or canton?

It reads parliamentary speeches from 8 countries (`aus`, `can`, `che`, `esp`, `mex`, `por`, `tur`, `usa`), finds every place and institution mentioned, and labels each one. A later step maps each to a state, province or canton.

The model is GPT-5 nano, run through the OpenAI Batch API. Python rules clean the output before and after the model.

## 2. Status

| Stage | Status |
|---|---|
| Extraction, all 8 countries | Done. Final files are in Dropbox. |
| Cleaning and audit across countries | Next |
| Geocoding (map to state/province/canton) | Code is here, not yet run |
| Constituency count (mention vs. speaker's home region) | After geocoding |

**Next milestone:** clean the references, geocode them, and deliver the final dataset to the PhD student.

Prompts are frozen. Fixes now go into Python post-processing or the limitations section.

## 3. Categories

The same definitions apply to every country.

| Code | Meaning |
|---|---|
| `C_1` | **Location**: region, country, continent, landmark, national park, etc. |
| `C_2` | **Other institution**: schools, committees, anything that employs people long term. |
| `C_3` | **Government-run institution** (even partly), **political party**, or **parliamentary procedure** (e.g. "Member for Ontario"). Not geocoded. |

Full column definitions: [`documents/data_catalogue.md`](documents/data_catalogue.md).

## 4. How the pipeline works

Same steps and same output format for every country. Run from the repo root. `<code>` is the 3-letter country code.

| Step | Script | What it does |
|---|---|---|
| 0 | `download_corpus.py` | Download `<code>_full_corpus.rds` from Dropbox into `data/`. |
| 0 | `make_gold_dataset.py` | Turn validated gold speeches into the final format, so they are never sent to the model again. |
| 1 | `preprocess_speeches.py` | Country-specific cleaning, 3-word minimum, remove already-processed speeches (`--exclude-ids`), optional random sample. |
| 2 | `build_batch_requests.py` | Split long speeches into overlapping chunks and write the batch files. |
| 3 | `batch_submit.py` | `submit`, `status`, `collect`. Refuses to submit the same file twice. |
| 4 | `retry_failed.py` | Re-ask chunks that came back empty or broken. |
| 5 | `merge_batch_results.py` | Merge answers, run Python post-processing, compute word positions. |
| 6 | `finalize_country.py` | Add the run to the country's final dataset and upload it to Dropbox. |

Python post-processing (in `src/common/`):
- Drop labels that are never references (bare "Senate", bill numbers, etc.).
- Fix categories by rule.
- Add mentions the model missed (repeat fill, longest reference first).
- All rules come from patterns mined in the data, not from the gold files.

Example for one wave:
```bash
python src/production/download_corpus.py can
python src/production/preprocess_speeches.py --input data/can_full_corpus.rds --country can --run-id can_w1 \
    --exclude-ids src/production/runs/can_final/processed_speech_ids.csv
python src/production/build_batch_requests.py --run-id can_w1
python src/production/batch_submit.py submit  --run-id can_w1     # then: status, collect
python src/production/retry_failed.py         --run-id can_w1 --results batch_output_001.jsonl
python src/production/merge_batch_results.py  --run-id can_w1 --results batch_output_001.jsonl src/production/runs/can_w1/retry_results.jsonl
python src/production/finalize_country.py     --country can --run-id can_w1
```
Submit one batch file at a time to stay under the OpenAI queue limit. The retry file goes last in the merge.

Helpers: `make_exclude_list.py` (exclude waves not yet finalized), `combine_runs.py`, `backfill_text_hash.py` (skip speeches with identical text), `archive_runs.py` and `backup_country_to_dropbox.py` (back up to Dropbox, then free local disk).

## 5. Geocoding

In `src/production/geocode/`:

1. `prepare_geocode.py` keeps `C_1` and `C_2` only. It removes duplicates. Country-level references stay blank. State names found in a lookup table (`geocode_gazetteer.py`) are filled directly. Everything else is written to one file of unique queries, plus a mapping file back to every speech and reference.
2. Send the unique queries to the Google Geocoding API. Each is sent once.
3. `apply_geocode_state.py` joins the answers back. It adds a `State` column and writes `<code>_final_references_state.rds`.

## 6. Validation

- Gold standard: 180 hand-checked speeches per country, plus fresh held-out sets to check the prompt does not memorize.
- `src/validation/batch_validate.py` runs a validation through the Batch API (`build`, `submit`, `status`, `collect`).
- Scores are precision and recall, strict and lenient. Target: 90% lenient.
- Gold files and run results are not in the repo. They live in Dropbox.

## 7. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then fill in your values
```

| Variable | Purpose |
|---|---|
| `<CODE>_API_KEY` | OpenAI key for the country, e.g. `CAN_API_KEY`. The name follows `COUNTRY` in `src/common/config.py`. |
| `OPENAI_MODEL` | Model name. |
| `DROPBOX_APP_KEY`, `DROPBOX_APP_SECRET`, `DROPBOX_REFRESH_TOKEN` | Dropbox access. |
| `LOCAL_TEMP_FOLDER` | Local working folder (default `./temp_output`). |

Set the country in `src/common/config.py`. Chunk size per country is set there too.

`.env` is git-ignored. Never commit keys.

## 8. Repository layout

```
prompts/       final prompt per country
src/common/    config, API client, scoring, Dropbox, per-country pre/post-processing
src/production/   the pipeline (section 4) and geocode/ (section 5)
src/validation/   gold-standard validation
documents/     data catalogue
```

## 9. Data and storage

- Speech corpora, gold files and all run outputs live in Dropbox (`Apps/entity_extraction_pipeline/<code>/`), not in git.
- Final output per country: `<code>/batch_output/<code>_final_references.rds`, plus `<code>_processed_speech_ids.csv`.
- Local run folders are in `src/production/runs/` and are git-ignored.

## 10. Related

**[Prompt Tuning Workbench](https://github.com/mcharur1/prompt-tuning-app)**: Streamlit and Docker app used to develop and validate the prompts in this repo.
