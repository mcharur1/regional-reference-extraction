# Regional Reference Extraction - Configuration

## Overview and Status

Extracting and classifying regional/institutional references from parliamentary speeches across 8 countries, using GPT-5 nano. Canada is finalized (90% precision, 89.4% recall). Each other country is  being tested and tuned independently.

## Setup (do this once, on your own machine)

1. Contact **Margarita** to get access to Github and Dropbox.

1. Clone the repo, then check out YOUR country's branch:
```
git clone https://github.com/mcharur1/regional-reference-extraction.git
cd regional-reference-extraction
git checkout country/<your-country> 
```
2. Create your virtual environment and install dependencies:
```
python -m venv .venv
source .venv/bin/activate # .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```
3. Copy `.env.example` to `.env` and fill in your OWN values:
   - `OPENAI_API_KEY` — ask **Margarita** for country-specific API key. Each country uses a separate key/account so testing budgets and rate limits stay independent.
   - Dropbox credentials — shared team Dropbox app, ask **Margarita** for the app key/secret/refresh token.

4. Confirm access works:
```
python -c "from common.dropbox_utilities import list_files; from common import config; list_files(config.DROPBOX_LOGS_FOLDER)"
```


# Regional Reference Extraction – User Manual

This repository contains the tools used to test an extraction prompt against a gold-standard speech sample, review disagreements, optionally correct the local gold/prediction files, rescore the run, archive the reviewed files to Dropbox, and analyze run performance and cost.

The intended workflow is:

```text
1. test_prompt.py
       ↓
2. review_discrepancies.py
       ↓
3. review.ipynb
       ↓
4. re-score from gold.py
       ↓
5. upload_changes_to_dropbox.py
       ↓
6. analyze_run.py
```

The important concept is the **run ID**. A run ID identifies one complete prompt test and ties together its gold snapshot, predictions, scores, logs, and later review files.

---

## Before you start

The installation/configuration steps are documented above. This portion of the guide assumes that the project is already installed and that the required environment variables and Dropbox/OpenAI access are working.

Before running a workflow, make sure you know:

- which `COUNTRY` you are testing (configured in `src/common/config.py`)
- which sample you are testing (`SAMPLE_KEY` in the scripts)
- which prompt file will be used (`prompts/<COUNTRY>.txt`)
- which speech IDs you want to test
- which **run ID** you are reviewing when you get to the review/rescoring steps

> **Important:** several scripts currently keep `SAMPLE_KEY` and/or `RUN_ID` as constants near the top of the file. Update these values before running the script for a different sample/run.

---

# 1. Run a prompt test with `test_prompt.py`

## What this does

`test_prompt.py` is the starting point for a new test run. It:

1. Creates a new UTC run ID.
2. Downloads the current master gold Excel file from Dropbox.
3. Saves a **frozen snapshot of the gold file** for this run.
4. Runs the configured OpenAI prompt against the selected speeches.
5. Handles long speeches by chunking them automatically.
6. Saves the model predictions, gold JSON, comparison CSV, and original score report.
7. Writes per-run/per-speech logs containing timing, token usage, number of API calls, references extracted, and estimated cost.
8. Uploads the run outputs and logs to the run's Dropbox folder.

The gold snapshot is important: the run can always be traced back to the exact gold data that was used when the test started.

## What you need to edit

Open `src/test_prompt.py` and look near the bottom within `main` for:

```python
#TARGET_IDS = 11111 # Run a single speech with id 1111
#TARGET_IDS = None # Run all speeches in file
TARGET_IDS = [134059,497692] ### UPDATE
```

Choose one of these patterns:

### Test selected speeches

```python
TARGET_IDS = [134059, 497692]
```

### Test one speech

```python
TARGET_IDS = [134059]
```

### Test the entire sample

```python
TARGET_IDS = None
```

For prompt testing, it is usually safest to start with a small list of speech IDs before running the full sample.

## Run it

From the repository's parent directory:

```bash
python -m src.test_prompt
```

The script prints the generated **run ID** near the beginning. Save that value; you will need it for the review and rescoring steps.

Example:

```text
Run ID: 20260911_095144
```

## What gets created

For a run such as `20260911_095144`, the local run directory is approximately:

```text
src/validation/results/<COUNTRY>/20260911_095144/
├── <country>_sample<SAMPLE>_<RUN_ID>_gold.xlsx
├── <country>_sample<SAMPLE>_<RUN_ID>_gold.json
├── <country>_sample<SAMPLE>_<RUN_ID>_predictions.json
├── <country>_sample<SAMPLE>_<RUN_ID>_comparison.csv
├── <country>_sample<SAMPLE>_<RUN_ID>_scores.json
└── logs/
    ├── <RUN_ID>_run_summary.json
    └── <RUN_ID>_speech_log.csv
```

The same run data is also uploaded to Dropbox under the run-specific folder.

## How scoring works at this stage

The original score is based on an **exact match of `(category, extracted_text)`**, after trimming whitespace and normalizing case. For example, two references with different wording do not count as the same reference even if they are semantically similar.

The main metrics are:

- **TP (true positive):** gold and model contain the same reference.
- **FP (false positive):** the model predicted a reference that is not in gold.
- **FN (false negative):** gold contains a reference that the model missed.
- **Precision:** how many model predictions were correct.
- **Recall:** how many gold references were found.
- **F1:** balance of precision and recall.

The three extraction categories are:

| Category | Meaning |
|---|---|
| `C_1` | Regional reference |
| `C_2` | Institutional reference |
| `C_3` | Parliamentary procedural / government body |

---

# 2. Review discrepancies with `review_discrepancies.py`

## What this does

`review_discrepancies.py` is a **review aid**, not an automatic correction tool.

It loads the gold and prediction JSON files for one run and shows, speech by speech:

- ✓ **MATCH** – exact gold/prediction match
- ✗ **MISSED (FN)** – present in gold but not predicted
- + **EXTRA (FP)** – predicted but not in gold
- ⚠ **POSSIBLE NEAR-MATCH** – an FN and FP in the same category that look similar enough to deserve human review

The near-match detection is deliberately conservative assistance only. It does **not** change the score or decide whether two strings should count as equivalent. The reviewer makes that decision.

## Set the run ID

At the top of `src/review_discrepancies.py`, update:

```python
RUN_ID = "20260911_095144"
```

to the run you want to review.

## Terminal usage

The module can be started directly:

```bash
python -m src.review_discrepancies
```

This loads the configured run and opens the next unreviewed speech in the terminal output.

The module also exposes functions that are convenient from Python/Jupyter:

```python
from src.review_discrepancies import *

load_data("20260911_095144")
review_speech(497692)
review_next()
list_unreviewed()
mark_reviewed(497692, "Near-match wording confirmed as equivalent")
```

### Useful commands

`review_speech(<speech_id>)`  
Review one specific speech.

`review_next()`  
Show the next speech that has not yet been marked reviewed.

`list_unreviewed()`  
Return the speech IDs that are still unreviewed.

`mark_reviewed(<speech_id>, "note")`  
Record that the speech has been reviewed and optionally save a note.

Review progress is saved immediately in:

```text
<country>_sample<SAMPLE>_<RUN_ID>_review_log.json
```

This means you can stop and continue reviewing later without losing which speeches have already been checked.

> **Important:** marking a speech as reviewed does not modify the gold data, predictions, or score. It only records review progress.

---

# 3. Use `review.ipynb` for interactive review

For most users, `review.ipynb` is the easiest interface for the review stage.

## Open the notebook

Open `src/review.ipynb` in Jupyter/VS Code and make sure the notebook is using the project's Python environment.

The first cell imports the review functions and loads the selected run:

```python
from src.review_discrepancies import (
    load_data,
    review_speech,
    review_next,
    mark_reviewed,
    list_unreviewed
)

load_data("20260911_095144")  # CHANGE THE RUN ID HERE
```

Replace the run ID with the run you created in step 1.

## Recommended review workflow

### Start with the next unreviewed speech

```python
review_next()
```

### Jump to a specific speech

```python
review_speech(497692)
```

### Record the review decision

```python
mark_reviewed(497692, "Near-match wording confirmed as equivalent")
```

Then continue with:

```python
review_next()
```

Repeat until `list_unreviewed()` is empty.

## What to look for

The purpose of the review is to decide whether an apparent discrepancy is a genuine extraction error or a gold/model wording issue that should be corrected in the local files before rescoring.

Pay particular attention to **POSSIBLE NEAR-MATCH** pairs. These are intentionally surfaced because exact-string scoring can turn a very small wording difference into one FN + one FP.

Do not change the score manually. The next step recomputes it from the edited JSON files.

---

# 4. Re-score from the reviewed gold/predictions with `re-score from gold.py`

## What this does

This script recalculates the scores from the **local** `gold.json` and `predictions.json` files.

It does **not**:

- call the OpenAI API
- download anything from Dropbox
- upload anything to Dropbox
- overwrite the original run score

Instead it creates/overwrites a separate reviewed score report and audit CSV.

## Before running it

If your review resulted in actual data corrections, edit the local run's:

```text
<country>_sample<SAMPLE>_<RUN_ID>_gold.json
<country>_sample<SAMPLE>_<RUN_ID>_predictions.json
```

Save those files in the run directory.

The script then scores exactly what is currently in those local JSON files.

## Set the run ID

Open `src/re-score from gold.py` and update:

```python
RUN_ID = "20260911_095144"
```

## Run it

Because the current filename contains spaces, run it directly as a file:

```bash
python "src/re-score from gold.py"
```

## Outputs

The script writes:

```text
<country>_sample<SAMPLE>_<RUN_ID>_rescored.json
<country>_sample<SAMPLE>_<RUN_ID>_rescored_audit.csv
```

The original file:

```text
<country>_sample<SAMPLE>_<RUN_ID>_scores.json
```

is intentionally left untouched.

The terminal output also shows the new precision, recall, and F1, followed by the original unmodified score when it is available.

### Why there are two score files

This is intentional and important for reproducibility:

```text
scores.json      = original score immediately after the LLM run
rescored.json    = score after manual review/corrections
```

You can therefore compare the original run against the reviewed result instead of losing the initial measurement.

---

# 5. Upload reviewed files with `upload_changes_to_dropbox.py`

## What this does

After review and rescoring are finished, this script uploads the reviewed local files to the same run's Dropbox folder.

It is designed so the **original run files are not overwritten**.

For example:

| Local reviewed file | Dropbox file |
|---|---|
| `_gold.json` | `_gold_reviewed.json` |
| `_predictions.json` | `_predictions_reviewed.json` |
| `_rescored.json` | `_rescored.json` |
| `_rescored_audit.csv` | `_rescored_audit.csv` |
| `_review_log.json` | `_review_log.json` |

The script skips files that do not exist locally, so not every file has to be present.

## Set the run ID

Open `src/upload_changes_to_dropbox.py` and update:

```python
RUN_ID = "20260910_091500"
```

to the run you just reviewed/rescored.

## Run it

```bash
python -m src.upload_changes_to_dropbox
```

## What remains untouched

The upload script deliberately does **not** replace the original:

- `predictions.json`
- `gold.json`
- `scores.json`
- `comparison.csv`

Instead, the reviewed versions sit beside the originals in Dropbox.

This gives you a clean audit trail of **what the model originally produced** and **what changed after human review**.

---

# 6. Analyze one or more runs with `analyze_run.py`

## What this does

`analyze_run.py` is for comparing runs after the testing/review process.

It downloads the run logs, original scores, and original predictions from Dropbox and combines them into a per-speech dataset. It also produces run-level summaries with:

- number of speeches
- number of chunked speeches
- API call count
- input/output token totals
- total estimated cost
- average cost per speech
- average precision/recall/F1
- total TP/FP/FN

It is especially useful when you are testing several prompt versions or running the same prompt across multiple samples.

## Analyze the latest available run

```bash
python -m src.analyze_run
```

With no arguments, the script selects the latest run ID it finds.

## Analyze one specific run

```bash
python -m src.analyze_run --run-id 20260911_095144
```

## Analyze all available runs

```bash
python -m src.analyze_run --all-runs
```

When analyzing all runs, a run that cannot be loaded is skipped and the remaining runs are combined.

## Output files

Results are saved locally under:

```text
src/validation/results/_analysis/
```

For a single run, you will get files similar to:

```text
<country>_<RUN_ID>_per_speech.csv
<country>_<RUN_ID>_run_summary.csv
<country>_<RUN_ID>_analysis.xlsx
```

For all runs:

```text
<country>_all_runs_per_speech.csv
<country>_all_runs_run_summary.csv
<country>_all_runs_analysis.xlsx
```

The Excel workbook contains two sheets:

- **Run Summary** – one row per run
- **Per Speech Detail** – one row per speech/run combination

> **Important:** `analyze_run.py` currently reads the original `scores.json` and original `predictions.json` from Dropbox. It does not use the `_reviewed` or `_rescored` files created by the manual-review workflow. Therefore its scores represent the original model run unless the analysis code is changed to use the reviewed files.

---

# Complete end-to-end workflow

## A. Start a new prompt test

1. Edit `TARGET_IDS` in `test_prompt.py`.
2. Run:

```bash
python -m src.test_prompt
```

3. Copy the printed run ID.

Example:

```text
20260911_095144
```

## B. Review the run

4. Put that run ID into `review_discrepancies.py`.
5. Open `review.ipynb`.
6. Run:

```python
load_data("20260911_095144")
```

7. Work through speeches with:

```python
review_next()
```

8. Mark each completed review:

```python
mark_reviewed(<speech_id>, "review note")
```

## C. Correct files and rescore, when needed

9. If review identifies a correction that should affect scoring, edit the local run's `gold.json` and/or `predictions.json`.
10. Update the `RUN_ID` in `re-score from gold.py`.
11. Run:

```bash
python "src/re-score from gold.py"
```

12. Compare the new `rescored.json` metrics with the original `scores.json`.

## D. Archive the reviewed version

13. Update the `RUN_ID` in `upload_changes_to_dropbox.py`.
14. Run:

```bash
python -m src.upload_changes_to_dropbox
```

15. The reviewed files are added to the run's Dropbox folder without replacing the originals.

## E. Analyze runs

16. For one run:

```bash
python -m src.analyze_run --run-id 20260911_095144
```

17. For all runs:

```bash
python -m src.analyze_run --all-runs
```

---

# Run folder and file naming

A typical run is organized around this stem:

```text
<country>_sample<SAMPLE>_<RUN_ID>
```

For example:

```text
canada_sample180_20260911_095144
```

That run may contain:

```text
canada_sample180_20260911_095144_gold.xlsx
canada_sample180_20260911_095144_gold.json
canada_sample180_20260911_095144_predictions.json
canada_sample180_20260911_095144_comparison.csv
canada_sample180_20260911_095144_scores.json
canada_sample180_20260911_095144_review_log.json
canada_sample180_20260911_095144_gold_reviewed.json
canada_sample180_20260911_095144_predictions_reviewed.json
canada_sample180_20260911_095144_rescored.json
canada_sample180_20260911_095144_rescored_audit.csv
```

The exact set depends on which stages of the workflow were completed.

---

# Common troubleshooting situations

## “No speeches matched TARGET_IDS.”

The IDs in `test_prompt.py` were not found in the downloaded gold file. Check the speech IDs and make sure you are testing the intended sample.

## A review script cannot find the gold/prediction files

Check that:

1. `test_prompt.py` completed successfully.
2. You copied the **exact run ID** from that run.
3. The `RUN_ID` in the review/rescoring script matches the run ID.
4. You are working in the same project/environment where the run folder was created.

## Rescoring says `gold.json` or `predictions.json` is missing

`re-score from gold.py` expects those files to exist in the selected run directory. Run `test_prompt.py` first, then make any manual edits to those local files, and run the rescorer again.

## I only want to review a few speeches

You do not need to review the whole run. Use:

```python
review_speech(497692)
```

for a specific speech, or use a small `TARGET_IDS` list in `test_prompt.py` when creating the test run.

## The model output looks different from the gold text but seems semantically equivalent

The scoring implementation uses exact `(category, extracted_text)` matching after normalization. A wording difference can therefore create one FP and one FN. Use the review tool's **POSSIBLE NEAR-MATCH** flag as a prompt for human inspection, then decide whether the underlying data should actually be changed before rescoring.

---

# Practical checklist

Before declaring a run complete, verify:

- [ ] Correct country/sample configured.
- [ ] Correct prompt file is being tested.
- [ ] `TARGET_IDS` contains the intended speeches.
- [ ] Run ID saved after `test_prompt.py` finishes.
- [ ] All intended speeches reviewed in `review.ipynb`.
- [ ] Review notes saved with `mark_reviewed()`.
- [ ] Any intentional manual corrections saved to the local JSON files.
- [ ] `re-score from gold.py` run after corrections.
- [ ] Original `scores.json` retained for comparison.
- [ ] Reviewed files uploaded to Dropbox.
- [ ] Final run analysis generated with `analyze_run.py` when needed.

---

# Quick command reference

```bash
# 1. Run prompt test
python -m src.test_prompt

# 2. Start terminal discrepancy review
python -m src.review_discrepancies

# 3. Re-score reviewed local files
python -m src.re_score_from_gold.py

# 4. Upload reviewed files to Dropbox
python -m src.upload_changes_to_dropbox

# 5. Analyze latest run
python -m src.analyze_run

# Analyze one specific run
python -m src.analyze_run --run-id 20260911_095144

# Analyze all runs
python -m src.analyze_run --all-runs
```

For interactive review, use `src/review.ipynb` between steps 2 and 4.

---

## Main Goal

**Arrive to a prompt that, after your human review, reaches a recall and precision of at least 90%. When such prompt is ready, commit ONLY the <country>.txt file to the main branch. NO OTHER FILES should be changed when merging a branch to main.**
