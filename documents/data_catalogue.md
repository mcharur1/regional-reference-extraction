# Data Catalogue: Extracted Regional and Institutional References

This catalogue documents the structure and the coding of the reference dataset produced by the extraction pipeline (`src/production/`). It applies to every country, because all countries share one output structure. The Mexican validation dataset (`runs/mex_gold_validation/`) is used as the worked example.

## 1. Files

| File | Unit of observation | Purpose |
|---|---|---|
| `final_references.csv` | One row per reference | Flat table intended for merging and geocoding |
| `final.json` | One record per speech | Full record, including speeches with no references, skipped speeches and run metadata |
| `processed_speech_ids.csv` | One row per speech | Speech IDs already processed; to be excluded from production batches |
| `gold_dataset_summary.json` | Dataset | Counts by status, category and source |

The pair (`speech_id`, `country`) identifies a speech uniquely; `speech_id` alone is only unique within a country. The pair (`speech_id`, `reference_id`) identifies a reference uniquely within a country.

## 2. Variables in `final_references.csv`

| Variable | Type | Description |
|---|---|---|
| `speech_id` | string/integer | Identifier of the speech (the `idx` column of the input corpus). |
| `reference_id` | integer | Running number of the reference within its speech, starting at 1, assigned in order of appearance in the speech. References without a position are numbered last. |
| `country` | string | Three-letter country code (`mex`, `can`, `aus`, `che`, `esp`, `por`, `tur`, `usa`). |
| `date` | date (YYYY-MM-DD) | Date of the speech. |
| `category` | string | Type of the reference: `C_1`, `C_2` or `C_3` (Section 3). |
| `extracted_text` | string | The reference exactly as written in the speech, without leading articles or honorifics. For `source = preprocess` it is the whole removed block (Section 4). |
| `location` | integer | One-based position of the first word of the reference in the original speech, counting words separated by whitespace. A string occurring several times receives one position per occurrence. Empty if the text could not be found verbatim. |
| `source` | string | Origin of the row: `llm`, `preprocess` or `gold` (Section 4). |
| `block_type` | string | Kind of procedural block; filled only when `source = preprocess` (Section 5). |

## 3. Categories (`category`)

The categories follow the coding scheme of the hand-coded validation samples.

| Code | Name | Content |
|---|---|---|
| `C_1` | Regional references | Place names (countries, states, cities, municipalities, localities, geographic features) and demonyms or place adjectives (for example, "mexicanos", "hidalguense"). |
| `C_2` | Institutional references | Named non-parliamentary institutions with a specific location, such as universities, schools, hospitals, museums, factories and companies. |
| `C_3` | Parliamentary, procedural or government bodies | Named legislative chambers, committees, ministries, agencies, courts and other governmental or procedural bodies (for example, "Cámara de Diputados", "Comisión de Salud"). |

Generic roles and functions without a proper name (for example, "el Gobierno", "el diputado", "el sistema educativo") are not references. The country-specific rules are in `prompts/<country>.txt`.

## 4. Source (`source`)

| Value | Meaning |
|---|---|
| `llm` | Extracted by the language model (gpt-5-nano, OpenAI Batch API) from the text sent to it. |
| `preprocess` | Extracted by deterministic rules before the model was called. The rules remove procedural boilerplate, such as letterheads and closings, from the speech and record each removed block as one `C_3` entry. These rules currently exist for Mexico only. |
| `gold` | Hand-coded by the research team and validated against the final prompt (Section 6). Present only in the validation dataset. |

The column permits the three origins to be distinguished, filtered or audited after merging production output with the validation dataset. It is not needed for geocoding.

## 5. Block type (`block_type`)

`block_type` is empty unless `source = preprocess`. It names the rule that removed the block (`src/common/mexico_preprocess.py`).

| Value | Block removed |
|---|---|
| `escudo_block` | Official letterhead beginning "«Escudo Nacional de los Estados Unidos Mexicanos." through the addressee line ("Presente"). |
| `institution_block` | Opening of a document issued by a named institution, ending at "Presente(s)". |
| `opening_addressee` | Opening line with office and addressee, ending at "Presente(s)". |
| `letterhead` | Escudo letterhead consisting only of short header lines, without an addressee. |
| `letterhead_institution` | Institutional letterhead without Escudo. |
| `closing` | Closing formula beginning "Atentamente" (place, date, signatory) up to the next document opener or the end of the speech. |
| `routing` | Routing line ("Se turna a la Comisión de …"). Removed only if routing preprocessing is switched on, which it is not in the current configuration. |

A block is stored as a single long `C_3` entry. In the validation dataset the hand-coded references located inside a removed block are replaced by that single entry, so that the dataset reproduces the output the pipeline generates.

## 6. Provenance of the Mexican validation dataset

The dataset combines the 179-speech validation sample (`mex_sample180_instplace.xlsx`) and the 150-speech held-out sample (`mex_heldout150_instplace.xlsx`), 329 speeches in total. Both samples were revised to the final extraction conventions (prompt v11 plus the rule that an institution followed by "en [place]" is one reference) and were the gold standards against which the final prompt was validated. Word positions were computed from the original speech text.

| Quantity | Value |
|---|---|
| Speeches | 329 (146 with references, 170 without, 13 below the three-word minimum) |
| References | 662 (`C_1` 268, `C_2` 41, `C_3` 353) |
| Rows with `source = gold` | 646 |
| Rows with `source = preprocess` | 16 |
| Gold references replaced by block entries | 26 |

## 7. Speech status (`final.json`)

| Status | Meaning |
|---|---|
| `processed` | The speech was processed and has at least one reference. |
| `processed_no_references` | The speech was processed and contains no reference. |
| `not_enough_words` | The speech has fewer than three words containing a letter, either originally or after preprocessing; it is never sent to the model. |
| `error` | At least one request failed; the speech must be re-run. |

Further fields of `final.json`: `skip_detail`, `preprocess` (rule applied and number of blocks), `n_words_original`, `n_words_sent`, `n_llm_refs`, `n_preprocess_blocks`, `meta.date`, `references`, `error` and `run` (run identifier, prompt hash, model).

## 8. Notes for use

- Speeches with `status = processed_no_references` or `not_enough_words` have no row in `final_references.csv`; they appear in `final.json` and in `processed_speech_ids.csv`.
- Long speeches are split into overlapping chunks of 300 words (Mexico) or 500 words (other countries); duplicates created by the overlap are removed, and positions refer to the original speech.
- The extracted strings are not normalised. Identical places may therefore appear in different spellings or inflections (for example, "Jalisco" and "jalisciense"), which should be considered at the geocoding stage.
