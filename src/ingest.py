"""
STAGE 1 - INGEST
Reads the raw CSV, does basic cleaning, checks for leaky columns, and splits it into train and test.
Output: data/processed/train.csv, data/processed/test.csv, data/processed/checks.json,
        data/processed/test_groups.csv (sensitive columns of the test rows, for the fairness report)
"""
import json

import pandas as pd

from checks import apply_joins, data_errors, find_free_text, id_columns, leakage_report, sample_rows, split_data
from utils import ROOT, fail, load_params, progress, write_manifest

p = load_params()
write_manifest(p)   # which data, settings, code and versions made this run
if p["base"]["task"] == "forecast":   # time series: src/forecasting.py
    import forecasting
    forecasting.ingest(p)
    raise SystemExit(0)
b, d = p["base"], p["data"]
progress(2, "Reading and cleaning data")

df = pd.read_csv(ROOT / d["raw_path"])
print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns from {d['raw_path']}")
join_notes = []
if d.get("joins"):   # columns from other files (holidays, prices, store details), matched on key columns
    try:
        df = apply_joins(df, d["joins"], base_dir=ROOT, notes=join_notes, dayfirst=bool(d.get("dayfirst")))
    except ValueError as e:
        fail(str(e))
    for n in join_notes:
        print(f"  note: {n}")

target = d["target"]
if target not in df.columns:
    fail(f"data.target '{target}' not found. Columns are: {list(df.columns)}")
split = d.get("split", "random")
group_col, time_col = d.get("group_column"), d.get("time_column")
for key, col in (("group_column", group_col), ("time_column", time_col)):
    if split == key.split("_")[0] and col not in df.columns:
        fail(f"data.{key} '{col}' not found. Columns are: {list(df.columns)}")

sensitive = d.get("sensitive_columns") or []
missing_sens = [c for c in sensitive if c not in df.columns]
if missing_sens:
    fail(f"data.sensitive_columns {missing_sens} not found. Columns are: {list(df.columns)}")

# 1. duplicates - checked on the ORIGINAL rows, before any column is removed.
#    (After dropping Name/ID columns, different people with the same age, class, fare...
#     would look identical and be deleted by mistake.)
if d.get("drop_duplicates", True):
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        print(f"  removed {before - len(df)} exact duplicate rows")

# 2. drop columns the user does not want (IDs, leaky columns...)
#    The group / time column is kept until after the split, because the split needs it.
keep = {group_col if split == "group" else None, time_col if split == "time" else None}
drop = [c for c in (d.get("drop_columns") or []) if c in df.columns and c not in keep]
missing = set(d.get("drop_columns") or []) - set(df.columns)
if missing:
    print(f"  note: drop_columns not found, ignored: {sorted(missing)}")
# sensitive columns are reported on even when they are not model inputs (kept aside before dropping)
groups_all = df[sensitive].copy()
df = df.drop(columns=drop)

# problems with THIS file for these settings (one answer only, empty target, too few groups): stop plainly
problems = data_errors(df, target, b["task"], group_column=group_col if split == "group" else None,
                       folds=int((p.get("compare") or {}).get("fold", 5)), test_size=d["test_size"])
if problems:
    fail("\n  - ".join([""] + problems).lstrip("\n"))

# 3. rows without a target are useless for training
before = len(df)
df = df.dropna(subset=[target])
if len(df) < before:
    print(f"  removed {before - len(df)} rows with empty target")

notes = list(join_notes)

# 4. quick look: train on a sample first (data.sample_rows), so big files give an answer in minutes
if d.get("sample_rows"):
    df, note = sample_rows(df, d["sample_rows"], target, b["task"],
                           group_column=group_col if split == "group" else None, seed=b["random_state"])
    if note:
        notes.append(note)
        print(f"  note: {note}")

# 5. split
try:
    train, test, split_notes = split_data(
        df, target, b["task"], method=split, test_size=d["test_size"],
        random_state=b["random_state"], stratify=d.get("stratify", True),
        group_column=group_col, time_column=time_col, dayfirst=bool(d.get("dayfirst")))
except ValueError as e:
    fail(str(e))
for n in split_notes:
    print(f"  note: {n}")
notes += split_notes

# 6. free text (comments, descriptions): as categories every sentence becomes its own value,
#    which the model can't learn from and which slows everything down.
#    Decided on the TRAINING rows only (CLAUDE.md rule 2), then applied to both parts.
text_action = d.get("free_text", "drop")
skip = {target, group_col, time_col}
free_text = find_free_text(train, [c for c in train.columns if c not in skip])
text_cols = [t["column"] for t in free_text]
if text_cols:
    if text_action == "drop":
        train, test = train.drop(columns=text_cols), test.drop(columns=text_cols)
        notes.append(f"removed free-text column(s) {text_cols}: sentences can't be used as categories "
                     "(data.free_text: use turns them into word counts instead)")
    elif text_action == "use":
        notes.append(f"free-text column(s) {text_cols} are turned into word counts (TF-IDF)")
    else:
        notes.append(f"free-text column(s) {text_cols} kept as categories (data.free_text: keep); "
                     "this rarely helps")
    print(f"  note: {notes[-1]}")

# 6b. ID columns (customer_id, order codes): they identify a row instead of describing it, so as inputs the
#     model memorises the training rows (ML-8). Same rule as the UI; decided on the TRAINING rows (rule 2).
#     Sentences are free text (step 6), not IDs.
ids = (id_columns(train, [c for c in train.columns if c not in skip and c not in text_cols])
       if d.get("drop_ids", True) else [])
if ids:
    train, test = train.drop(columns=ids), test.drop(columns=ids)
    notes.append(f"left out ID column(s) {ids}: they identify a row instead of describing it, so the model "
                 "would memorise them (data.drop_ids: false keeps them)")
    print(f"  note: {notes[-1]}")

# 7. leakage check - on TRAIN rows only, so the test set stays untouched
action = d.get("leakage_check", "warn")
leak, dropped = [], []
if action != "off":
    progress(4, "Checking for columns that give away the answer")
    feature_cols = [c for c in train.columns if c not in (target, group_col, time_col) and c not in text_cols]
    leak = leakage_report(train, target, b["task"], columns=feature_cols,
                          threshold=d.get("leakage_threshold", 0.98), seed=b["random_state"])
    for r in [r for r in leak if r["suspicious"]]:
        print(f"  WARNING: '{r['column']}' alone predicts {target} with {r['metric']} {r['score']}. "
              "Check that it is known BEFORE the outcome; if not, add it to drop_columns.")
        if action == "drop":
            dropped.append(r["column"])
    if dropped:
        train, test = train.drop(columns=dropped), test.drop(columns=dropped)
        notes.append(f"dropped suspicious column(s) {dropped} (data.leakage_check: drop)")
        print(f"  dropped suspicious column(s): {dropped}")

out = ROOT / "data/processed"
out.mkdir(parents=True, exist_ok=True)
train.to_csv(out / "train.csv", index=False)
test.to_csv(out / "test.csv", index=False)
groups_all.loc[test.index].to_csv(out / "test_groups.csv", index=False)   # same row order as test.csv
json.dump({"split": split, "split_notes": notes, "leakage": leak[:15],
           "suspicious_columns": [r["column"] for r in leak if r["suspicious"]],
           "dropped_columns": dropped, "id_columns": ids,
           "free_text": free_text, "free_text_action": text_action,
           "text_features": text_cols if text_action == "use" else []},
          open(out / "checks.json", "w"), indent=2)
print(f"Train: {train.shape}  Test: {test.shape}")
progress(6, f"Split done: {len(train)} train rows, {len(test)} test rows")
if b["task"] == "classification":
    print("Class balance (train):\n" + train[target].value_counts(normalize=True).round(3).to_string())
