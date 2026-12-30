# Which Regions Do Legislators Talk About?

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white)
![Google Geocoding](https://img.shields.io/badge/Google_Geocoding-4285F4?style=flat-square&logo=googlemaps&logoColor=white)
![R](https://img.shields.io/badge/R_.rds-276DC3?style=flat-square&logo=r&logoColor=white)

An LLM pipeline that reads 4.4 million parliamentary speeches from 8 countries, finds every place and institution mentioned, and assigns each one to a State, the first-level region of its country (state, province, canton, territory).

## In one minute

**The question.** Do members of parliament talk more about their own region? To answer it, someone has to know which regions every speech mentions. Nobody can read 4.4 million speeches, so we built a pipeline that does it and checks itself.

**The idea.** A language model reads each speech and lists the places and institutions in it. Plain Python rules fix its mistakes. Then each name is matched to a State: first with free lookup tables, then Google Maps, then a second model for the hard cases. People check samples at every stage.

| Mention in a speech | Type | State |
|---|---|---|
| "Calgary" | Place (`C_1`) | Alberta |
| "University of Toronto" | Institution (`C_2`) | Ontario |
| "Bank of Canada" | Government-run (`C_3`) | none, never geocoded |

## Results

| | |
|---|---|
| Countries | Australia, Canada, Switzerland, Spain, Mexico, Portugal, Turkey, United States |
| Speeches read | 4.4 million |
| References found | 22.9 million, of which 15.4 million are places or institutions (`C_1`, `C_2`) |
| References with a State | 5.59 million: 94.7% of those that can have one |
| Extraction quality | Each country's prompt was tested on 180 hand-coded speeches and on blind held-out sets, with a 90% target on precision and recall |
| State accuracy | About 95.7%, estimated from a hand check of 215 strings |

When a State is not certain, the pipeline leaves it blank. A blank costs a few references. A wrong State would be an error in the data.

## How it works

```mermaid
flowchart LR
    A[Speeches] --> B[Clean and split]
    B --> C[GPT-5 nano<br/>one prompt per country]
    C --> D[Python rules<br/>fix and complete]
    D --> E[References<br/>C_1 / C_2 / C_3]
    E --> F[Local tables]
    F --> G[Google Geocoding]
    G --> H[Judge model<br/>gpt-6.2-sol]
    H --> I[Final review]
    I --> J[Final dataset<br/>with State]
```

## Design choices

- **Frozen prompts.** Once a prompt passes validation it never changes. Every fix is a Python rule mined from the data, so each change is visible, testable and can be undone.
- **Tested against people.** Hand-coded gold speeches (never sent to the model) and blind held-out sets show whether a prompt really works or just memorises.
- **Cheapest method first.** Free lookup tables settle 3.85 million of the 5.59 million States. Google and the judge model only see what is left.
- **Each name is resolved once.** A cleaned string gets one State, which is copied to every reference that has it. This turns millions of references into far fewer lookups.
- **Batch API for every run.** Runs are cheaper, can be resumed, and the submit script refuses to send the same file twice.
- **No circular logic.** A State is never chosen using the speaker's own region, because the study later compares the two.
- **Time-aware.** An institution gets the State it had on the day of the speech, but only when two independent requests to the model agree on the dates.
- **Nothing silently deleted.** Every row keeps its source, and every State records the method that gave it.

## Categories

The same three categories apply to every country.

| Code | Meaning |
|---|---|
| `C_1` | **Location**: region, country, landmark, national park, etc. |
| `C_2` | **Other institution**: schools, hospitals, companies, anything that employs people long term. |
| `C_3` | **Government-run institution**, political party or parliamentary procedure (e.g. "Member for Ontario"). Not geocoded. |

## Repository

```
prompts/           final prompt for each country
src/common/        config, API client, scoring, Dropbox, per-country rules
src/production/    extraction pipeline, and geocode/ for the State step
src/validation/    gold-standard validation
documents/         data catalogue and pipeline reference
```

- Every script, command and setup step: [`documents/pipeline_scripts.md`](documents/pipeline_scripts.md)
- Every file and column of the final dataset: [`documents/data_catalogue.md`](documents/data_catalogue.md)

Quick start:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then add your own keys; .env is git-ignored
```

## Data

Speech corpora, gold files and all outputs live in Dropbox, not in git. The final dataset has five files per country; the file to use is `<code>_final_references_state.rds` (or its `.csv.gz` copy).

## Status

Extraction, cleaning and State assignment are done for all 8 countries. Next: counting how often each speaker mentions their own region.

## Related

**[Prompt Tuning Workbench](https://github.com/mcharur1/prompt-tuning-app)**: Streamlit and Docker app used to develop and validate the prompts in this repo.
