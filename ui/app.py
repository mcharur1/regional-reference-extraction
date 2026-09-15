import streamlit as st
import pandas as pd

import backend

st.set_page_config(page_title="Prompt Tuning Workbench", page_icon="🗳️", layout="wide")

status = backend.config_status()
country = backend.active_country()

st.sidebar.title("🗳️ Prompt Workbench")
st.sidebar.markdown(f"**Country:** {country['name']} (`{country['code']}`)")

if not status["ok"]:
    st.error("Setup isn't complete yet.")
    for m in status["missing"]:
        st.write(f"- `{m}`")
    st.stop()

if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = backend.load_prompt_from_disk()

top_run, top_review, top_history = st.tabs(["▶ Run", "🔍 Review", "📜 History"])

# =========================================================================
# RUN TAB
# =========================================================================
with top_run:
    st.header(f"Prompt — {country['name']}")
    col_a, col_b = st.columns([5, 1])
    with col_a:
        st.session_state.prompt_text = st.text_area(
            "Editable prompt (session-only until you explicitly save it as official below)",
            value=st.session_state.prompt_text, height=300)
    with col_b:
        st.write("")
        if st.button("↩ Reset editor to official version"):
            st.session_state.prompt_text = backend.load_prompt_from_disk()
            st.rerun()

    official_text = backend.load_prompt_from_disk()
    official_hash = backend.prompt_hash(official_text)
    editor_hash = backend.prompt_hash(st.session_state.prompt_text)
    is_dirty = editor_hash != official_hash
    if is_dirty:
        st.caption(f"🟡 Editor differs from official — editor hash `{editor_hash}`, official hash `{official_hash}`.")
    else:
        st.caption(f"🟢 Editor matches the official version — hash `{official_hash}`.")

    with st.expander("⭐ Save this prompt as official", expanded=False):
        st.caption(
            "Required: a short note on what changed and why. This is permanent and shows up "
            "in the History tab. Tip: if you've already cleaned up noise in the Review tab, "
            "save from here afterward — the score attached to this note will automatically "
            "prefer that reviewed number over the raw model output."
        )
        msg = st.text_area(
            "What changed and why", key="official_msg", height=80,
            placeholder="e.g. Excluded party names from C_1; 90.2% precision / 89.8% recall after review of run 20260915_101500.",
        )
        if st.button("⭐ Save as official", type="primary", disabled=not msg.strip()):
            entry = backend.save_as_official(st.session_state.prompt_text, msg)
            if entry["dropbox_synced"]:
                st.success(f"Saved as the new official prompt (hash `{entry['prompt_hash']}`) and synced to Dropbox.")
            else:
                st.warning(f"Saved LOCALLY as the new official prompt (hash `{entry['prompt_hash']}`), "
                           f"but the Dropbox sync failed — it will still work, just not backed up remotely yet.")
            st.rerun()

    tab_quick, tab_full = st.tabs(["⚡ Quick test (1–10 speeches)", "🐢 Full sample test (~180 speeches)"])

    with tab_quick:
        st.caption("Fast, iteration-friendly. Saved locally under its own run ID, so it's reviewable and shows up in History.")
        if st.button("🔄 Refresh sample from Dropbox"):
            backend.get_gold(force_refresh=True)
            st.rerun()

        options = backend.speech_picker_options()
        label_by_id = dict(options)
        chosen = st.multiselect("Speeches to test", options=[sid for sid, _ in options],
                                 format_func=lambda sid: label_by_id.get(sid, str(sid)), max_selections=10)

        if st.button("▶ Run quick test", type="primary", disabled=not chosen):
            with st.spinner(f"Running {len(chosen)} speech(es)..."):
                st.session_state.quick_result = backend.quick_test(st.session_state.prompt_text, chosen)

        if "quick_result" in st.session_state:
            result = st.session_state.quick_result
            overall = result["report"]["overall"]
            st.success(f"Saved locally as run `{result['run_id']}` — open it in the **Review** tab, "
                        f"or find it later in **History**.")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{overall['precision']*100:.1f}%")
            m2.metric("Recall", f"{overall['recall']*100:.1f}%")
            m3.metric("F1", f"{overall['f1']*100:.1f}%")
            m4.metric("Took", f"{result['elapsed_seconds']:.1f}s")

            if st.button("☁️ Archive this run to Dropbox"):
                uploaded = backend.push_original_run_to_dropbox(result["run_id"])
                st.success(f"Uploaded: {', '.join(uploaded)}")

            rows = [{"speech_id": sid,
                     **{f"{cat} extracted": "; ".join(r["extracted_text"] for r in refs if r.get("category") == cat) or "—"
                        for cat in ["C_1", "C_2", "C_3"]}}
                    for sid, refs in result["preds"].items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tab_full:
        st.caption("~180 speeches, 30–60+ min. Keep the computer awake; you can close this tab and come back.")
        status_f = backend.get_full_test_status()

        if status_f["state"] == "idle":
            if st.button("🚀 Start full sample test", type="primary"):
                run_id = backend.start_full_sample_test(st.session_state.prompt_text)
                st.success(f"Started run `{run_id}`.")
                st.rerun()

        elif status_f["state"] == "running":
            @st.fragment(run_every="5s")
            def show_progress():
                s = backend.get_full_test_status()
                current, total = s.get("current", 0), s.get("total", 0) or 1
                st.progress(current / total, text=f"{current} of {total} done")
                if st.button("🔄 Refresh now"):
                    st.rerun()
            show_progress()

        elif status_f["state"] in ("interrupted", "error"):
            st.warning(f"Run `{status_f['run_id']}` did not finish cleanly.")
            if st.button("🚀 Start a new full sample test"):
                run_id = backend.start_full_sample_test(st.session_state.prompt_text)
                st.rerun()

        elif status_f["state"] == "done":
            st.success(f"Run `{status_f['run_id']}` finished — open it in the **Review** tab, "
                        f"or find it later in **History**.")
            overall = status_f.get("overall", {})
            if overall:
                m1, m2, m3 = st.columns(3)
                m1.metric("Precision", f"{overall['precision']*100:.1f}%")
                m2.metric("Recall", f"{overall['recall']*100:.1f}%")
                m3.metric("F1", f"{overall['f1']*100:.1f}%")
            if st.button("🚀 Run again"):
                run_id = backend.start_full_sample_test(st.session_state.prompt_text)
                st.rerun()

# =========================================================================
# REVIEW TAB
# =========================================================================
with top_review:
    st.header("Review a run")
    st.caption(
        "Fix negligible wording differences by editing the text directly, or fix a "
        "genuine gold-standard error — no new API calls. Confirming an item as a "
        "genuine error does NOT change the score; only text edits do. Every "
        "individual occurrence is shown separately, including duplicates."
    )

    runs = backend.list_local_runs()
    if not runs:
        st.info("No reviewable runs yet — run a quick test or full sample test first.")
        st.stop()

    def _fmt(r):
        o = r["overall"] or {}
        p = f"P={o.get('precision','—')} R={o.get('recall','—')}" if o else "no score"
        return f"{r['run_id']} · {r['run_type']} · {r.get('num_speeches','?')} speeches · {p}"

    picked = st.selectbox("Choose a run", options=runs, format_func=_fmt)

    if st.button("📂 Load this run for review"):
        st.session_state.review = backend.load_run_for_review(picked["run_id"])
        st.session_state.review_idx = 0
        st.rerun()

    if "review" not in st.session_state or st.session_state.review["run_id"] != picked["run_id"]:
        st.stop()

    rv = st.session_state.review
    gold, preds, review_log = rv["gold"], rv["preds"], rv["review_log"]

    def _autosave():
        """Called after every edit so nothing is lost even if the browser
        closes before the explicit 'Save review locally' click below."""
        backend.save_reviewed_files(rv["run_id"], gold, preds, review_log)

    live_report = backend.rescore(preds, gold)
    lo = live_report["overall"]
    orig = (rv["original_report"] or {}).get("overall", {})

    st.subheader("Score — original vs. after your edits (live)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{lo['precision']*100:.1f}%",
              f"{(lo['precision']-orig.get('precision',lo['precision']))*100:+.1f} pp from edits")
    c2.metric("Recall", f"{lo['recall']*100:.1f}%",
              f"{(lo['recall']-orig.get('recall',lo['recall']))*100:+.1f} pp from edits")
    c3.metric("F1", f"{lo['f1']*100:.1f}%")

    # --- Pending "update the Excel master" reminders --------------------
    pending = backend.pending_excel_updates(review_log)
    if pending:
        with st.container(border=True):
            st.warning(
                f"⚠️ **{len(pending)} gold edit(s) made in this review are NOT yet reflected "
                f"in the Dropbox master file.** They only affect re-scoring of THIS run. "
                f"The next full-sample test re-downloads `{backend.gold_master_filename()}` "
                f"fresh from Dropbox and will NOT see these fixes until you edit it there too."
            )
            for item in pending:
                arrow = f"`{item['old_text'] or '(none)'}` → `{item['new_text'] or '(deleted)'}`"
                st.markdown(f"- Speech `{item['speech_id']}` · column **{item['column']}** · {arrow}")
            if st.button("✅ I've updated the Excel master — clear these reminders"):
                backend.clear_gold_edit_reminders(review_log)
                _autosave()
                st.rerun()

    st.divider()

    all_ids = sorted(set(gold.keys()) | set(preds.keys()))
    only_issues = st.checkbox("Show only speeches with unresolved discrepancies", value=True)
    if only_issues:
        issue_ids = [sid for sid in all_ids
                     if live_report["by_speech"].get(sid, {}).get("status") == "evaluated"
                     and (live_report["by_speech"][sid]["fp"] or live_report["by_speech"][sid]["fn"])]
        display_ids = issue_ids or all_ids
    else:
        display_ids = all_ids

    if "review_idx" not in st.session_state:
        st.session_state.review_idx = 0
    st.session_state.review_idx = min(st.session_state.review_idx, len(display_ids) - 1)

    nav1, nav2, nav3 = st.columns([1, 3, 1])
    with nav1:
        if st.button("⬅ Prev") and st.session_state.review_idx > 0:
            st.session_state.review_idx -= 1
    with nav3:
        if st.button("Next ➡") and st.session_state.review_idx < len(display_ids) - 1:
            st.session_state.review_idx += 1
    with nav2:
        sid = st.selectbox("Speech", display_ids, index=st.session_state.review_idx,
                            format_func=lambda s: f"{s}" + ("  ✅ reviewed" if s in review_log else ""))
        st.session_state.review_idx = display_ids.index(sid)

    view = backend.build_speech_review(preds, gold, sid)
    st.markdown(f"### Speech `{sid}`" + ("  ✅" if sid in review_log else ""))

    cat_labels = {"C_1": "C_1 — Regional", "C_2": "C_2 — Institutional", "C_3": "C_3 — Procedural/Body"}

    def render_item(kind, gold_ref_id, pred_ref_id, gold_default, pred_default, hint=""):
        """One discrepancy INSTANCE (never a group/count) -- free-text edit
        boxes for both sides, plus a 'confirm as genuine' path that shows
        the actual text (in red, since it represents a real error) instead
        of hiding it."""
        key = backend._issue_key(sid, cat, kind, gold_ref_id, pred_ref_id)

        if backend.is_issue_confirmed(review_log, key):
            detail = {
                "missed": f"Gold: `{gold_default}` — model did not predict this.",
                "extra": f"Predicted: `{pred_default}` — not present in gold.",
                "near_match": f"Gold: `{gold_default}` vs. Predicted: `{pred_default}` — kept as genuinely different.",
            }[kind]
            st.error(f"✅ Confirmed genuine {kind.replace('_', ' ')} — left unchanged. {detail}")
            if st.button("↩ Reopen", key=f"reopen_{key}"):
                backend.reopen_issue(review_log, key)
                _autosave()
                st.rerun()
            return

        if hint:
            st.markdown(hint)

        with st.form(key=f"form_{key}"):
            colg, colp = st.columns(2)
            gold_val = colg.text_input("Gold text (blank = remove from gold)",
                                        value=gold_default, key=f"gold_{key}")
            pred_val = colp.text_input("Predicted text (blank = remove from predictions)",
                                        value=pred_default, key=f"pred_{key}")
            saved = st.form_submit_button("💾 Save changes")

        if saved:
            changed, gold_edited = backend.apply_instance_edit(
                gold, preds, sid, cat, gold_ref_id, pred_ref_id,
                gold_default, pred_default, gold_val, pred_val,
            )
            if gold_edited:
                backend.record_gold_edit_reminder(review_log, sid, cat, gold_default, gold_val)
            if changed:
                _autosave()
                st.rerun()
            else:
                st.info("No change detected.")

        if st.button("✅ Confirm as genuine — leave unchanged", key=f"confirm_{key}"):
            backend.confirm_issue(review_log, key)
            _autosave()
            st.rerun()

    for cat, data in view["categories"].items():
        if not (data["matched"] or data["near_matches"] or data["plain_missed"] or data["plain_extra"]):
            continue
        st.markdown(f"#### {cat_labels[cat]}")

        for m in data["matched"]:
            st.markdown(f"✓ MATCH — `{m['text']}`")

        for nm in data["near_matches"]:
            m, e, sim = nm["missed"], nm["extra"], nm["similarity"]
            render_item("near_match", m["gold_ref_id"], e["pred_ref_id"], m["text"], e["text"],
                        hint=f"⚠️ Near-match (similarity {sim})")

        for m in data["plain_missed"]:
            render_item("missed", m["gold_ref_id"], None, m["text"], "", hint="✗ MISSED (FN)")

        for e in data["plain_extra"]:
            render_item("extra", None, e["pred_ref_id"], "", e["text"], hint="+ EXTRA (FP)")

    st.divider()
    note = st.text_input("Review note for this speech (optional)")
    if st.button("Mark this speech reviewed"):
        backend.mark_speech_reviewed(review_log, sid, note)
        _autosave()
        st.rerun()

    st.divider()
    st.subheader("Save & archive")
    if pending:
        st.caption(f"⚠️ {len(pending)} pending Excel-master reminder(s) — see banner above. "
                    f"Pushing to Dropbox uploads corrected JSON files only; it does NOT fix the Excel master.")
    s1, s2 = st.columns(2)
    with s1:
        if st.button("💾 Save review locally", type="primary"):
            report, paths = backend.save_reviewed_files(rv["run_id"], gold, preds, review_log)
            st.success(f"Saved. New precision={report['overall']['precision']} recall={report['overall']['recall']}")
    with s2:
        if st.button("☁️ Push reviewed files to Dropbox"):
            result = backend.push_reviewed_to_dropbox(rv["run_id"])
            st.success(f"Uploaded to `{result['dropbox_dir']}`: {', '.join(result['uploaded']) or 'nothing new'}")

# =========================================================================
# HISTORY TAB
# =========================================================================
with top_history:
    st.header("Prompt history")
    st.caption("Every officially saved version (with your notes) plus every tested version, saved or not.")

    sub_official, sub_all = st.tabs(["⭐ Official versions (changelog)", "🧪 All tested versions"])

    with sub_official:
        entries = backend.load_changelog()
        if not entries:
            st.info("No official version saved yet. Use the ⭐ Save as official panel in the Run tab.")
        else:
            for i in range(len(entries) - 1, -1, -1):
                e = entries[i]
                is_current = (i == len(entries) - 1)
                with st.container(border=True):
                    label = f"{'⭐ CURRENT OFFICIAL — ' if is_current else ''}{e['timestamp']}"
                    st.markdown(f"**{label}**")
                    st.markdown(f"> {e['message']}")
                    if e.get("best_known_score"):
                        s = e["best_known_score"]
                        st.caption(f"Best known score: precision={s.get('precision')} "
                                   f"recall={s.get('recall')} f1={s.get('f1')}")
                    else:
                        st.caption("No matching tested run found for this exact text "
                                   "(may have been hand-edited after its last test).")
                    st.caption(f"hash `{e['prompt_hash']}`")

                    b1, b2 = st.columns(2)
                    if b1.button("📝 Load into editor", key=f"load_official_{i}"):
                        st.session_state.prompt_text = e["prompt_snapshot"]
                        st.success("Loaded into editor — go to the Run tab to test or tweak further.")
                    if not is_current:
                        if b2.button("⏪ Revert to this version now", key=f"revert_official_{i}"):
                            backend.revert_to_changelog_entry(i)
                            st.session_state.prompt_text = e["prompt_snapshot"]
                            st.success("Reverted — this is now the official prompt.")
                            st.rerun()

    with sub_all:
        versions = backend.list_all_tested_versions()
        if not versions:
            st.info("No tested runs yet.")
        else:
            rows = []
            for v in versions:
                o = v["overall"] or {}
                rows.append({
                    "run_id": v["run_id"], "type": v["run_type"],
                    "precision": o.get("precision"), "recall": o.get("recall"), "f1": o.get("f1"),
                    "score basis": v["score_source"] or "—", "prompt hash": v["prompt_hash"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            pick = st.selectbox(
                "Load a specific run's exact prompt into the editor",
                options=versions,
                format_func=lambda v: f"{v['run_id']} ({v['run_type']}, hash {v['prompt_hash']})",
            )
            if st.button("📝 Load this run's prompt into editor"):
                st.session_state.prompt_text = pick["prompt_text"]
                st.success("Loaded — go to the Run tab.")