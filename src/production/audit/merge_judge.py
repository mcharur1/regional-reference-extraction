"""Merge the context-judge verdicts (full stage) into the cleaning action tables. Finals are never modified.
  python src/production/audit/merge_judge.py --work src/production/runs/finals/_work [--countries aus can ...]
Reads  _work/clean_<c>_actions.csv (clean_rules.py apply), _work/ctx_<c>_full_samples.csv (context_judge.py collect --stage full), _work/<c>.parquet.
Writes _work/clean_<c>_final_actions.csv (same columns as the actions table; rule = judge_<reason>) and _work/merge_judge_report.csv.
A verdict applies to every reference of that string in that speech. Verdict -> action: federal_government/federal_building -> C_3;
treaty, language, ethnic_group, federal_constitution -> DROP. Anything already in the actions table (e.g. echo drops) is kept as is."""
import argparse
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
VA = {'federal_government': 'C_3', 'federal_building': 'C_3', 'treaty': 'DROP', 'language': 'DROP', 'ethnic_group': 'DROP', 'federal_constitution': 'DROP'}
ALL = ['aus', 'can', 'che', 'esp', 'mex', 'por', 'tur', 'usa']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', default='src/production/runs/finals/_work'); ap.add_argument('--countries', nargs='*', default=ALL)
    ap.add_argument('--out'); a = ap.parse_args(); W = Path(a.work); O = Path(a.out) if a.out else W; rep = []
    for c in a.countries:
        base = pd.read_csv(W / f'clean_{c}_actions.csv', dtype=str, keep_default_na=False)
        j = pd.read_csv(W / f'ctx_{c}_full_samples.csv', dtype=str, keep_default_na=False)
        j = j[j.verdict.isin(VA) & (j.acts == 'True')][['extracted_text', 'speech_id', 'reason', 'verdict']].drop_duplicates(['extracted_text', 'speech_id'])
        t = pq.read_table(W / f'{c}.parquet', columns=['speech_id', 'reference_id', 'extracted_text', 'category'])
        t = pd.DataFrame({k: t[k].cast(pa.string()).to_pandas() for k in t.column_names})
        t = t[t.category.isin(['C_1', 'C_2'])].merge(j, on=['speech_id', 'extracted_text'], how='inner')
        t = t.rename(columns={'category': 'old_category'}); t['rule'] = 'judge_' + t.reason; t['action'] = t.verdict.map(VA)
        t['new_category'] = t.action.where(t.action != 'DROP', '')
        have = set(zip(base.speech_id, base.reference_id)); t = t[[k not in have for k in zip(t.speech_id, t.reference_id)]]
        fin = pd.concat([base, t[base.columns]], ignore_index=True); fin.to_csv(O / f'clean_{c}_final_actions.csv', index=False)
        for (r, v, ac), g in t.groupby(['rule', 'verdict', 'action']): rep.append(dict(country=c, rule=r, verdict=v, action=ac, refs=len(g), strings=g.extracted_text.nunique()))
        print(f'{c}: {len(base):,} cleaning actions + {len(t):,} judge actions = {len(fin):,}', flush=True)
    r = pd.DataFrame(rep); r.to_csv(O / 'merge_judge_report.csv', index=False)
    if len(r): print(r.pivot_table(index=['rule', 'action'], columns='country', values='refs', aggfunc='sum', fill_value=0).to_string())
if __name__ == '__main__': main()
