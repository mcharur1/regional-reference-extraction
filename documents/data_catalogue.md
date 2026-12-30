# Data catalogue

Every column of every file. `<c>` is the country code. A blank means no value.

The files belong to two stages:

| Stage | Files | Columns |
| --- | --- | --- |
| Extraction phase | `<c>_final_references.rds`, `<c>_processed_speech_ids.csv` | All their columns; the first nine columns of the State file. |
| Geocoding phase | `<c>_final_references_state.rds` and `.csv.gz`, `<c>_string_state.csv` | The columns added to the State file (the cleaning columns and the State columns); all of the string table. |

# Part 1. Extraction phase

Which references were found in the speeches, and what happened to each speech.

## 1. `<c>_final_references.rds`

**Purpose:** the record of what the model and the rules extracted, exactly as it came out. It is the base of every other file and is never changed. Use it to check the extraction or to start from the raw references.

One row per reference. Key: (`speech_id`, `reference_id`).

| Column | Type | Meaning |
| --- | --- | --- |
| speech_id | text | Id of the speech. |
| reference_id | integer | Running number of the reference within the speech. |
| country | text | Country code. |
| date | text | Date of the speech, YYYY-MM-DD. Turkey has the placeholder 1970-01-01. |
| category | text | C_1 a place or demonym; C_2 an institution outside parliament and the federal government; C_3 a parliamentary or federal body, an MP, a party. As extracted. |
| extracted_text | text | The reference, copied as written in the speech. |
| location | integer | One-based position of the first word of the reference in the original speech, counting words separated by whitespace. A string that occurs several times has one row, and one position, per occurrence. Blank if the text could not be found word for word. |
| source | text | How the row was made: `llm` (the model, gpt-5-nano), `repeat_fill` (another occurrence of a reference the model found once), `gold` (hand-coded speech), `duplicate_of` (copied from an identical speech), `preprocess` (a procedural block removed by rule before the model, such as a letterhead or closing, stored as one C_3 row), `aus_lexicon` or `che_lexicon` (lexicon pass for mentions the model drops), `claude` (Mexico, 198 rows, coded by Claude). |
| block_type | text | Only for `preprocess` rows: the rule that removed the block (table below). Blank otherwise. |

**block_type values** (Mexico: `src/common/mexico_preprocess.py`; Switzerland: `speaker_label`)

| Value | Block removed |
| --- | --- |
| escudo_block | Official letterhead from "Escudo Nacional" to the addressee line ("Presente"). |
| institution_block | Opening of a document issued by a named institution, ending at "Presente(s)". |
| opening_addressee | Opening line with office and addressee, ending at "Presente(s)". |
| letterhead | Letterhead of short header lines, with no addressee. |
| letterhead_institution | Institutional letterhead without the Escudo. |
| closing | Closing formula ("Atentamente"): place, date and signatory. |
| speaker_label | Switzerland: the label that names the speaker. |

## 2. `<c>_processed_speech_ids.csv`

**Purpose:** shows what happened to every speech, including the speeches with no reference. Use it as the denominator (for example, mentions per speech) and to see which speeches were skipped or copied.

One row per speech received.

| Column | Meaning |
| --- | --- |
| speech_id | Id of the speech; joins to the final file. |
| country | Country code. |
| status | `processed` (has references), `processed_no_references`, `not_enough_words` (3 words or fewer, not sent), `duplicate` (same text as another speech, processed once). |
| run | The batch run that processed it. |
| text_hash | Fingerprint of the text, used to find identical speeches. |
| duplicate_of | For duplicates: the speech whose result was copied. |

# Part 2. Geocoding phase

Which State each reference belongs to. The cleaning columns come from the supervisors' rulings, which are applied before the State is assigned.

## 3. `<c>_final_references_state.rds` and `.csv.gz`

**Purpose:** the dataset for analysis. It has every row of the final file plus the State and the cleaned category, so each reference can be compared with the State a speaker represents. The `.csv.gz` file is the same table for Python and other tools.

The first nine columns are those of section 1 (extraction phase), in the same order. The columns below are added by the geocoding phase.

**Added by the cleaning step (the supervisors' rulings)**

| Column | Meaning |
| --- | --- |
| category_clean | The category after the supervisors' rulings. Blank for dropped rows. |
| cleaning_action | Blank (kept), `recategorised`, `dropped` or `echo_dropped` (the model repeated a prompt example that is not in the speech). |

**Added by the State step**

| Column | Meaning |
| --- | --- |
| geocode_query_id | Id of the cleaned string. Joins to `<c>_string_state.csv` (column `query_id`). Blank for C_3 and dropped rows. |
| State | The State, spelled as in the country's unit list. A comma-separated list when the reference covers several States. Blank when there is none (see `state_status`). |
| n_states | Number of States in the list. |
| state_multi | TRUE for a list of several States, FALSE for one State, blank for none. |
| state_method | Which stage gave the State (values below). |
| state_check | How the State was confirmed (values below). |
| state_status | Why the row has or has no State (values below). |
| state_first_pass | The State before the final review. Differs from `State` where the review changed it. |

**state_method**

| Value | Stage |
| --- | --- |
| local | Local table of names and States. |
| google | Google Geocoding, restricted to the country. |
| sol_place | The judge model (gpt-6.2-sol) read the name alone. |
| sol_hq | The judge model gave the institution's headquarters. |
| sol_hq_year | Headquarters at the year of the speech (the institution had moved). |
| sol_ctx | Context pass: the model read up to three mentions. |
| sol_ctx_fill | Context pass settled a place that Google had flagged. |
| sol_ctx_full | Final review: full read of the string. |
| sol_ctx_mention | Final review: each mention read separately. |
| sol_multi | A name covering several States (river, bay, macro-region). |
| territory_rule | The five U.S. territories, assigned by rule. |
| census_table | U.S. census table of places and their States. |
| hand_check | Set by hand. |

**state_check**

| Value | Meaning |
| --- | --- |
| context_agrees | The context pass confirmed the State. |
| full_read_agrees | The final review's full read gave the same State. |
| full_read_replaced | The final review's full read gave a different State, which replaced it. |
| replacement_rejected | The final review proposed a replacement, which was rejected; the earlier State stays. |
| mention_read | The State comes from reading each mention. |
| unsettled | Could not be settled: no State. |
| hand_checked | Confirmed or set by hand. |
| blank | Not applicable. |

**state_status**

| Value | Meaning |
| --- | --- |
| resolved | Has a State. |
| country_level | The country itself or its people ("Portugal", "portugueses"), or a list covering more than half of the units. |
| not_geocoded | Not a place of the country: a foreign place or institution, a supranational body, or not a place. |
| foreign_place | Google or the model placed it in a unit of another country. |
| no_state | The model answered blank because the name is unknown or it was unsure. |
| ambiguous | The name exists in several States and the context did not settle it. |
| speaker_dependent | The State depends on who is speaking ("our region"): none is chosen. |
| not_geocoded_c3 | Category C_3: never geocoded. |
| dropped_by_cleaning | Dropped by the rulings. |
| other | A few unclassified strings. |

## 4. `<c>_string_state.csv`

**Purpose:** shows how each State was decided. The same name appears in thousands of references, so each name is resolved once here and copied to every reference. Use it to audit a State, to see why a string has none, or to find which strings are ambiguous.

One row per cleaned string (a reference reduced to a query: articles, suffixes and descriptors removed). Every reference with the same string gets the same State. This table is the lookup before the final review; the references file is the authority.

| Column | Meaning |
| --- | --- |
| query_id | Id of the string. Equals `geocode_query_id` in the State file. |
| geocode_query | The cleaned string. |
| categories | The categories of the references that share it (C_1, C_2, or C_1\|C_2). Blank for strings settled by rule. |
| n_references | Number of references that share it. |
| label | What the model said the string is: SP place in the country, SI institution with one headquarters in the country, MR region spanning several States, AMB ambiguous, NAT the country or its people, SUP supranational, FP foreign place, FI foreign institution, NP not a place. Blank for strings settled by rule. |
| lookup | The standard form of the place sent to Google or the model. |
| lookup_type | P place, I institution. |
| State, n_states, state_multi, state_method, state_check | As in section 3. |
| status | As `state_status` in section 3. |
| detail | Short note on how the status was reached (for example `local_table\|SP`, `context pass, conf H`, `google flagged`). |
| send_id | Id of the request that carried the string, for tracing. |
