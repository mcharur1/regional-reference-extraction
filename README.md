# Which Regions Do Legislators Talk About? Extracting Places and Institutions from Parliamentary Speeches with an LLM Pipeline
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) 
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white) 
![Google Geocoding](https://img.shields.io/badge/Google_Geocoding-4285F4?style=flat-square&logo=googlemaps&logoColor=white) 
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) 
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

## 1. What this project is

We extract and classify regional/institutional references from parliamentary
speeches across 8 countries (Canada, USA, Australia, Spain, Mexico,
Switzerland, Portugal, Turkey) using OpenAI's GPT-5 nano. Every reference
found in a speech gets classified into one of three categories:

| Category | Meaning |
|---|---|
| `C_1` | **Regional Reference** — a substantive geographic claim |
| `C_2` | **Institutional Reference** — a named institution/organization tied to a place |
| `C_3` | **Parliamentary Procedural / Government Body** — titles, federal metonymy, political parties (excluded from the final research metric) |

Canada's prompt is finalized (90% precision, 89.4% recall). Each of the
other 7 countries is being independently tuned by one Research Assistant
(RA), working in their own git branch with their own OpenAI API key, using
the tool described in this README.

**Main goal:** get every country's prompt to **at least 90% precision and
90% recall**, the same way Canada's was reached.

---

## 2. What changed (read this even if you used this repo before)

This repo used to be a set of command-line scripts run directly with
`python -m src.something`, with `RUN_ID` and `TARGET_IDS` hand-edited inside
files before every run. **That workflow is gone.**

Everything is now done through a **browser-based app**, run locally via
Docker. You will almost never touch a terminal again except for the
one-time setup below and the final "hand it off to Margarita" step at the
very end.

The underlying Python logic (`src/common/*`, `src/test_prompt.py`,
`src/review_discrepancies.py`, `src/rescore_from_gold.py`, etc.) still
exists and still does the real work — the app is a wrapper around it, not
a replacement for it.

---

## 3. How the pieces fit together

- **Docker** packages the whole app (Python + all dependencies + the
  browser UI) so it runs identically on any RA's Windows or Mac machine.
- **Streamlit** is the browser UI framework — it's what shows up at
  `localhost:8501`.
- **Your git branch** (`country/<yourcountry>`) holds two files that
  matter for the final handoff: `prompts/<country>.txt` (the actual
  prompt) and `prompts/<country>_changelog.json` (your saved-version
  history with notes). Everything else in the repo is shared code you
  don't need to touch.
- **Dropbox** is the team's shared remote storage — the 180-speech gold
  standard sample lives there, and full-sample test runs automatically
  archive their results there too.
- **Your own machine's disk** is where everything else lives while
  you're actively working — quick tests, review edits, etc. This is all
  visible under `src/validation/results/<country>/` if you're curious,
  but you should never need to open those files directly.

---

## 4. One-time setup (do this once, on your own machine)

1. **Contact Margarita** to get:
   - GitHub access
   - Your country-specific OpenAI API key
   - The shared Dropbox app credentials

2. **Install two programs**, if you don't already have them:
   - **Git** — [git-scm.com](https://git-scm.com/downloads)
   - **Docker Desktop** — [docker.com](https://www.docker.com/products/docker-desktop/) — after installing, open it once and leave it running in the background. This is what actually runs the app.

3. **Open a terminal** (Terminal on Mac, PowerShell/Command Prompt on
   Windows) and paste these commands one at a time, replacing
   `<your-country>` with your actual country (e.g. `aus`, `mex`, `che`,
   `esp`, `por`, `tur`, `usa`):
   ```bash
   git clone https://github.com/mcharur1/regional-reference-extraction.git
   cd regional-reference-extraction
   git checkout country/<your-country>
   ```

4. **Create your `.env` file**: copy `.env.example` to a new file named
   `.env` in the same folder, then fill in:
   - `OPENAI_API_KEY` → the key Margarita gave you for your country
   - `OPENAI_MODEL` → as provided (leave as-is unless told otherwise)
   - `DROPBOX_APP_KEY`, `DROPBOX_APP_SECRET`, `DROPBOX_REFRESH_TOKEN` →
     the shared Dropbox credentials Margarita gave you

5. **Build and start the app** (still in that same terminal):
   ```bash
   docker compose up --build
   ```
   The first time, this takes a few minutes — it's downloading and
   installing everything. Leave this terminal window open.

6. **Open your browser** and go to:
   ```
   http://localhost:8501
   ```
   You should see the workbench, with your country's name in the sidebar.

That's it — setup is done. You will not need to repeat any of this unless
Margarita tells you the app itself has been updated.

---

## 5. Starting the app (every day you work on this)

1. Make sure Docker Desktop is open (it can just be sitting in the
   background/system tray — you don't need to click into it).
2. In a terminal, `cd` into the `regional-reference-extraction` folder,
   then run:
   ```bash
   docker compose up
   ```
   (No `--build` needed day-to-day — that's only for the first time, or
   when Margarita tells you the app itself changed.)
3. Go to `http://localhost:8501` in your browser.
4. **When you're done for the day:** go back to that terminal window and
   press `Ctrl+C`, or just close the terminal window.

> ⚠️ **Keep your computer awake (not asleep) while a Full Sample Test is
> running.** Closing a laptop lid puts it to sleep and pauses everything,
> including the model calls already in progress. Being idle (screen
> dimmed, no typing) is fine — just don't let the machine fully sleep.
> - **Mac:** System Settings → Lock Screen → turn off "Turn display off"
>   restrictions while plugged in, or run `caffeinate` in a second
>   terminal tab.
> - **Windows:** Settings → Power & Battery → set sleep to "Never" while
>   plugged in, for the duration of the run.

---

## 6. Using the UI — full walkthrough

The app has three tabs across the top: **▶ Run**, **🔍 Review**, and
**📜 History**. Here's exactly what each does and how to know what state
you're in at every step.

### 6.1 Sidebar

The left sidebar always shows your country name — this is fixed per
branch and can't be changed from the UI. If instead you see a red error
about missing setup values, your `.env` file is incomplete; check Step 4
above.

### 6.2 ▶ Run tab

#### The prompt editor

A large text box holding your country's prompt. You can edit it freely —
**nothing is saved anywhere until you explicitly click "Save as
official"** (see below). Below the box, a caption tells you your current
state:

- 🟢 **"Editor matches the official version"** — no unsaved edits.
- 🟡 **"Editor differs from official"** — you've typed changes that exist
  only in this browser tab right now. Refreshing the page or closing the
  tab loses them **unless** you've already tested them (testing saves a
  snapshot — see Quick/Full Test below) or saved them as official.

Click **"↩ Reset editor to official version"** any time to throw away
your edits and reload what's actually saved on disk.

#### ⭐ Save this prompt as official

This is how a version becomes "the" prompt for your country — the one
that eventually gets merged into the main project.

1. Click to expand the **"⭐ Save this prompt as official"** panel.
2. Type a **required** note describing what changed and why — e.g.
   *"Excluded party names from C_1; 90.2% precision / 89.8% recall after
   review of run 20260915_101500."* You cannot save without typing
   something here.
3. Click **"⭐ Save as official"**.

What this actually does:
- Overwrites `prompts/<country>.txt` on your disk with the current editor
  text.
- Appends a permanent entry — your note, timestamp, and the best known
  score for this exact text — to `prompts/<country>_changelog.json`.
- Backs both files up to Dropbox as well (if that fails, you'll see a
  warning, but the local save — the one that matters — still succeeded).

You'll see a green confirmation banner with the version's hash when it
works. Both files it touches are visible in **History → ⭐ Official
versions** immediately after.

> 💡 **Tip:** save as official *after* you've cleaned up noise in the
> Review tab (see 6.3) — the note-attached score automatically prefers
> that cleaned-up number over the raw, unreviewed model output, when
> both exist for that exact prompt text.

#### ⚡ Quick test (1–10 speeches)

For fast iteration while you're actively tweaking wording.

1. Click **"🔄 Refresh sample from Dropbox"** the first time (or any time
   you suspect the master gold file changed).
2. Pick up to 10 speeches from the dropdown.
3. Click **"▶ Run quick test"**. This takes seconds to a couple of
   minutes depending on how many you picked.
4. Results appear immediately: Precision / Recall / F1 metrics, how long
   it took, and a table of exactly what was extracted per speech.

You'll see: *"Saved locally as run `20260915_142201` — open it in the
Review tab, or find it later in History."* **This confirms the test was
saved** — every quick test, whether or not you like the result, is kept
on disk under its own run ID and shows up later in the Review and History
tabs. Nothing about a quick test touches Dropbox automatically — if you
specifically want this one archived remotely, click **"☁️ Archive this
run to Dropbox."**

#### 🐢 Full sample test (~180 speeches)

For a real, complete evaluation — this is the number you'll ultimately
quote in your changelog note.

1. Click **"🚀 Start full sample test."**
2. A progress bar appears immediately: *"X of 180 done."* This updates
   automatically every 5 seconds.
3. **You can close this browser tab and come back later** — even reopen
   it from a different browser window — and the progress bar picks up
   exactly where it left off, because progress is tracked on disk, not
   in your browser. This is a genuine "kick it off and walk away" action;
   it takes 30–60+ minutes.
4. When it's done, the tab shows **"Run `...` finished"** along with
   final Precision/Recall/F1, and offers a downloadable comparison CSV.

If you ever see **"did not finish cleanly"** (state: interrupted or
error), it means the container was stopped or crashed mid-run (e.g. your
computer went to sleep, or Docker was closed). Just click **"🚀 Start a
new full sample test"** — there's no cleanup needed, it just starts a
fresh run.

A completed full sample test **is always saved** — both locally and to
Dropbox automatically, with no extra click needed. This matches how
`test_prompt.py` always worked; the UI just triggers it and shows you the
progress.

### 6.3 🔍 Review tab

This is where you fix **noise** — cases where the model was arguably
right but worded things slightly differently than gold, or cases where
gold itself is simply wrong — *without* calling the API again. This is
free and instant.

#### Choosing and loading a run

1. Pick any run from the dropdown — quick or full, doesn't matter. Each
   entry shows the run ID, whether it was quick/full, how many speeches,
   and its current precision/recall.
2. Click **"📂 Load this run for review."**

If you'd already started reviewing this run before, it automatically
resumes from where you left off — your previous edits are preserved (see
"autosave" below), so reopening a run never loses progress.

#### The live score panel

At the top, you'll see **Precision / Recall / F1**, with a small "+X.X pp
from edits" indicator showing how much your review changes have moved the
score compared to the model's original, unedited output. This updates
**instantly** as you make edits below — no need to click anything to see
it change.

#### ⚠️ Pending Excel-master reminders

If you ever edit gold's text (not just the prediction's), a **yellow
warning banner** appears at the top listing exactly which speech, which
column, and what changed. Read this carefully:

> Your edit only affects re-scoring of **this specific run**. The next
> Full Sample Test re-downloads the master gold Excel file fresh from
> Dropbox, and will **not** see your fix unless you also make the same
> edit in the actual Excel file in Dropbox.

Once you've gone and fixed the Excel master file yourself, click **"✅
I've updated the Excel master — clear these reminders"** to dismiss the
banner. Until you do, it stays visible as your to-do list every time you
reopen this run.

#### Navigating speeches

- Check **"Show only speeches with unresolved discrepancies"** (on by
  default) to skip speeches that already score perfectly, so you're not
  wasting time scrolling past speeches with nothing to fix.
- Use **⬅ Prev / Next ➡**, or jump directly via the speech dropdown —
  speeches you've already marked reviewed show a ✅ next to their ID.

#### Reading a speech's results

Under each category (`C_1`/`C_2`/`C_3`), you'll see one row **per
individual occurrence** — duplicates are never merged. If "France" was
said 3 times and only 2 were correctly caught, you'll see exactly 3 rows:

- **✓ MATCH — `France`** (×2) — plain text, nothing to do.
- **⚠️ Near-match** — gold and prediction disagree only slightly (e.g.
  "the United States" vs. "United States") — flagged for your judgment.
- **✗ MISSED (FN)** — gold has it, the model didn't extract it.
- **+ EXTRA (FP)** — the model extracted it, gold doesn't have it.

#### Fixing a discrepancy

Every near-match, missed, or extra row has **two editable text boxes**:
**"Gold text"** and **"Predicted text."** Type the correct wording into
either box and click **💾 Save changes**:

- Editing the **gold** box fixes "gold was wrong" cases → this also
  triggers the pending-Excel reminder above.
- Editing the **predicted** box fixes "model's wording was basically
  right, just phrased differently" cases.
- Clearing a box entirely removes that entry; typing into a previously
  empty box adds a brand-new one.
- The live score at the top updates the instant you save.

#### Confirming a genuine error

If, after looking, the discrepancy is a **real** model mistake (a true
miss or a true false positive) — not something you want to fix — click
**"✅ Confirm as genuine — leave unchanged."**

- The row turns into a **red box** (🔴 — red because it represents a real,
  unresolved error) showing the exact text involved, so you can always
  see what it was without re-opening anything.
- **Confirming does *not* change the score** — a genuine error should
  still count against precision/recall. It only stops that row from
  cluttering your view every time you revisit this speech, and records
  that you've already looked at it and made a deliberate decision.
- Click **"↩ Reopen"** any time to bring it back if you change your mind.

#### How do I know something is reviewed?

Two independent signals, at two different levels of granularity:

1. **Per-speech**: type an optional note and click **"Mark this speech
   reviewed."** The speech then shows a ✅ next to its ID everywhere it
   appears in the dropdown — this is how you track "have I looked at
   this speech at all."
2. **Per-discrepancy**: any row you've clicked "Confirm as genuine" on
   turns red and stays that way — this is how you track "have I made a
   decision about this specific issue," independent of whether you've
   formally marked the whole speech reviewed yet.

#### How do I know something is saved?

This is the part worth being very precise about:

- **Every single edit, confirm, or "mark reviewed" click autosaves
  immediately** to your local disk. You do not need to click anything
  extra for an individual change to survive a browser refresh or a
  closed tab.
- The big **"💾 Save review locally"** button at the bottom does the
  exact same save — it exists as a deliberate checkpoint/confirmation
  moment, not because edits are otherwise at risk. Clicking it shows you
  the resulting precision/recall directly in a success message.
- **"☁️ Push reviewed files to Dropbox"** is a *separate*, manual step —
  autosave never touches Dropbox. Click this when you want your reviewed
  version backed up remotely (e.g. before ending your session for the
  day). It uploads your reviewed gold/predictions/rescored-score files
  under distinct filenames — it never overwrites the original,
  unreviewed run files, so both versions always exist side by side.

### 6.4 📜 History tab

Two sub-tabs.

#### ⭐ Official versions (changelog)

Every version you've ever explicitly saved via "Save as official," most
recent first. The very top one is marked **"⭐ CURRENT OFFICIAL"** — this
is what's actually sitting in `prompts/<country>.txt` right now. Each
entry shows:
- Your note, in full.
- The best known score for that exact text (if any test run matches it).
- Its hash — a short fingerprint useful for double-checking two versions
  are (or aren't) identical.

Two buttons per entry:
- **"📝 Load into editor"** — pulls that old text into the Run tab's
  editor without changing what's officially saved. Good for comparing or
  continuing to tweak an older idea.
- **"⏪ Revert to this version now"** — makes that old version the new
  official one, immediately, with one click. This itself creates a new,
  auto-labeled changelog entry (*"Reverted to version saved
  <timestamp>..."*), so a revert is never a silent, untracked action —
  it's fully visible in the history too.

#### 🧪 All tested versions

Every run ever performed, saved-as-official or not, quick or full,
with its score and the exact prompt hash that produced it. This is your
full experimentation log. Pick any row and click **"📝 Load this run's
prompt into editor"** to pull that exact historical prompt back into the
Run tab — useful for "wait, what did I actually write three tests ago
when I got that better recall number?"

---

## 7. "Is it saved?" — quick reference table

| Action | Where it's saved | When | Reversible? |
|---|---|---|---|
| Typing in the prompt editor | Nowhere (browser session only) | N/A | Yes — just don't save/test it |
| Quick test | Local disk, own run ID | Immediately after the test runs | N/A — it's a permanent record, but doesn't affect the official prompt |
| Full sample test | Local disk **and** Dropbox, own run ID | Automatically at the end of the run | Same as above |
| Editing/confirming in Review tab | Local disk (autosave) | After every single click | Yes — edit again, or "Reopen" a confirmed item |
| "Save review locally" button | Local disk | On click (same as autosave — a checkpoint) | Yes |
| "Push reviewed files to Dropbox" | Dropbox | On click, manual | N/A — originals are never overwritten |
| "Save as official" | `prompts/<country>.txt` + `prompts/<country>_changelog.json` on disk, plus Dropbox backup | On click | Yes — via "Revert to this version" in History |

---

## 8. Reaching 90/90 — the final step

Once your **Full Sample Test**, ideally after a pass through the
**Review tab** to clean out noise, shows **≥90% precision and ≥90%
recall**, and you've clicked **"⭐ Save as official"** with a note stating
that final score:

You do **not** need to know git, GitHub, or how to open a pull request.
Here's exactly what to do:

1. Open a terminal, `cd` into the `regional-reference-extraction` folder,
   and paste these three commands (Docker doesn't need to be running for
   this part):
   ```bash
   git add prompts/<your-country>.txt prompts/<your-country>_changelog.json
   git commit -m "Final prompt for <your-country> — 90%+ precision/recall"
   git push origin country/<your-country>
   ```
2. **Email Margarita** with:
   - Your country
   - Final precision and recall numbers
   - Confirmation that you ran the three commands above successfully
   - The `run_id` of the full sample test you're quoting
   - Wait for next steps

---

<details>
<summary><b>9. Troubleshooting</b></summary>

- **`ModuleNotFoundError` or any Python traceback on the page** — this
  is a code bug, not a setup problem. Take a screenshot and send it to
  Margarita; don't try to fix it yourself.
- **"port is already allocated" when running `docker compose up`** —
  something else on your machine is using port 8501. Ask Margarita for
  the one-line fix (changing the port number in `docker-compose.yml`).
- **Blank page / "can't connect" in the browser** — the container is
  probably still starting up. Check the terminal for a line like *"You
  can now view your Streamlit app"* before refreshing the browser.
- **"Missing .env values" error inside the app** — open your `.env` file
  and confirm every value from Step 4 of setup is actually filled in,
  with no extra quotes or spaces.
- **A Full Sample Test says "interrupted"** — your computer likely went
  to sleep, or you closed Docker Desktop mid-run. Just start a new one;
  nothing needs manual cleanup.
- **I reviewed a run before this feature update and now some items I
  confirmed show up as new/unconfirmed again** — this is a one-time,
  known side effect of an internal fix. Just re-confirm them; new
  confirmations from now on will persist correctly.

</details>

<details>
<summary><b>10. Reference: where everything actually lives</b></summary>

| What | Location |
|---|---|
| Your prompt (the official one) | `prompts/<country>.txt` |
| Your changelog | `prompts/<country>_changelog.json` |
| Every run's raw data (predictions, gold, scores) | `src/validation/results/<country>/<run_id>/` on your disk |
| Reviewed/rescored versions of a run | Same folder, filenames ending in `_reviewed`/`_rescored` — originals never overwritten |
| Full-sample run archive | Mirrored to Dropbox at `/<country>/temp_output/<run_id>/` |
| Master gold-standard sample | Dropbox, `/<country>/<country>_sample180.xlsx` |

</details>

<details>
<summary><b>11. Cheat sheet</b></summary>

```
Every day:
  docker compose up          → open http://localhost:8501

Iterate on wording:
  Run tab → edit prompt → Quick test → check results

Full evaluation:
  Run tab → Full sample test → wait (or walk away) → check results

Clean up noise (free, no API calls):
  Review tab → pick run → load → edit text / confirm genuine errors
  → (autosaves automatically; push to Dropbox when you want a backup)

Lock in a version:
  Run tab → ⭐ Save as official → required note → Save

See everything that's happened:
  History tab → ⭐ Official versions   (your saved milestones)
              → 🧪 All tested versions (every run, ever)

Reached 90/90:
  git add / commit / push (3 commands, see Section 8)
  → email Margarita
```

</details>
