# Regional Reference Extraction

Extracting and classifying regional/institutional references from
parliamentary speeches across 8 countries, using GPT-5 nano.

## Project status
Canada is finalized (90% precision, 89.4% recall). Each other country is
being tested and tuned independently, one country per branch.

## Setup (do this once, on your own machine)

1. Clone the repo, then check out YOUR country's branch:
```
git clone <repo-url>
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
   - `OPENAI_API_KEY` — ask **Margarita** for country-specific API key.
     Each country uses a separate key/account so testing budgets and rate
     limits stay independent.
   - Dropbox credentials — shared team Dropbox app, ask **Margarita**
     for the app key/secret/refresh token.

4. Confirm access works:
```
python -c "from common.dropbox_utilities import list_files; from common import config; list_files(config.DROPBOX_LOGS_FOLDER)"
```


## Prompt Engineering Workflow

1. A country's gold-standard file lives in dropbox `validation/gold_standard/<country>_sample1.xlsx`.
2. Your prompt lives at `prompts/<country>.txt` — start from a copy of a
   validated country's prompt (Canada is the reference implementation) and
   adapt the "Country context" section and worked examples; keep the rule
   logic itself unchanged unless you find a genuine gap.
3. Test against a handful of speeches first:
```
python -m src.test_prompt
```
   (edit `COUNTRY_KEY` and `TARGET_IDS` at the top of the file)

4. Review results speech-by-speech:
```
python -m src.review_discrepancies
```
   Fix genuine gold-standard errors directly in the Excel file as you go.

5. Re-score without re-running the model (free, no API cost):
```
python -m src.rescore_from_gold
```
6. Every run automatically logs to `logs/<country>/` locally and in
   Dropbox, and every predictions/gold/scores file is saved with a
   timestamp — nothing is ever overwritten. If you want to compare two
   points in time (e.g., before vs. after a round of gold corrections),
   just look at the two timestamped files in Dropbox.

## When your country is ready

Target: precision and recall both comfortably above 90%, consistent with
Canada. Once there, open a PR from your branch into `main`.

## Questions
[project owner contact]