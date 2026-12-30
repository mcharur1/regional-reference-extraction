# Pipeline reference: scripts, commands and setup

Step-by-step detail for people who want to run or audit the pipeline. The overview is in the main [README](../README.md).

## 1. How the pipeline works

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

## 2. Geocoding: assigning a State

In `src/production/geocode/`. Every C_1 and C_2 reference gets a State. Each reference is reduced to a cleaned string, each string is resolved once, and its State is copied to every reference with that string. C_3 is never geocoded. The judge model (gpt-6.2-sol) runs through the OpenAI Batch API.

| Stage | Scripts | What it does |
|---|---|---|
| Prepare | `apply_cleaning.py`, `prepare_geocode.py` | Apply the supervisors' rulings, then build the cleaned strings and the map back to every reference. |
| Label | `label_strings.py`, `amb_judge.py`, `apply_labels.py` | Label each string (place, institution, foreign, ambiguous, ...). |
| Local tables | `local_state.py`, `geocode_gazetteer.py`, `geocode_gazetteer_local.py` | Settle names that have one possible State, at no cost. |
| Google | `geocode_google.py` | Google Geocoding for the remaining places. |
| Judge model | `sol_hq.py`, `sol_ctx.py`, `sol_multi.py` | Headquarters of institutions, places read in context, and names that cover several States. |
| Rules | `territory_rules.py`, `state_canon.py` | U.S. territories, and one spelling per State. |
| Combine | `build_string_state.py` | One State per string, with the method that gave it. |
| Final review | `sol_ctx_full.py`, `sol_ctx_mention.py`, `sol_replaced_decide.py`, `sol_hq_year.py`, `sol_hq_year_recheck.py`, `finalize_state.py` | Re-read what the context pass could not confirm, and give moved institutions the State of the speech year. |
| Output | `apply_state_v2.py`, `build_final_folder.py` | Add the State columns to each country's final references, and build the five files per country. |
| Checks | `make_state_check.py` | Hand-check sheets. |

`src/production/runs/state_hand_overrides.csv` holds the hand corrections that the final review reads. Order of the final steps: `finalize_state.py`, then `apply_state_v2.py`, then `build_final_folder.py`.
`apply_geocode_state.py` is the first version of the output step and is replaced by `apply_state_v2.py`.

## 3. Validation

- Gold standard: 180 hand-checked speeches per country, plus fresh held-out sets to check the prompt does not memorize.
- `src/validation/batch_validate.py` runs a validation through the Batch API (`build`, `submit`, `status`, `collect`).
- Scores are precision and recall, strict and lenient. Target: 90% lenient.
- Gold files and run results are not in the repo. They live in Dropbox.

## 4. Setup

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
