"""
Use the trained model on NEW data (not part of the DVC pipeline).

    python src/predict.py --input new_customers.csv --output predictions.csv
    python src/predict.py --input new_customers.csv --explain      # + top 3 reasons per row

The input CSV needs the same feature columns as training (target column not needed).
Columns are checked against models/schema.json first: a missing column or text in a number
column stops with a clear error instead of silently giving wrong predictions.
"""
import argparse
import sys

import pandas as pd

from utils import ROOT, load_params, load_schema, predict_frame, pycaret_module

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, help="CSV with new rows")
ap.add_argument("--output", default="predictions.csv")
ap.add_argument("--explain", type=int, nargs="?", const=2000, default=0, metavar="N",
                help="add reason_1..3 columns (why this prediction) for the first N rows (default 2000)")
ap.add_argument("--explain-method", choices=["auto", "shap", "swap"], default="auto",
                help="auto: exact SHAP for tree models when the shap extra is installed, else column swap")
args = ap.parse_args()

p = load_params()
if p["base"]["task"] == "forecast":   # forecast the steps after the end of the input history
    import forecasting
    try:
        out, notes = forecasting.predict_future(p, load_schema(), pd.read_csv(args.input))
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    for n in notes:
        print(f"note: {n}")
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} forecast rows to {args.output}")
    sys.exit(0)
pc = pycaret_module(p["base"]["task"])
model = pc.load_model(str(ROOT / "models/model"), verbose=False)
schema = load_schema()
if schema is None:
    print("note: models/schema.json not found (model trained by an older version); columns not checked")

df = pd.read_csv(args.input)
try:
    out, notes = predict_frame(pc, model, df, schema, target=p["data"]["target"], explain=args.explain,
                               explain_method=args.explain_method)
except ValueError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(2)
for n in notes:
    print(f"note: {n}")
if args.explain and out.attrs.get("reason_method"):   # the API tells the user how exact the reasons are (ML-7)
    print(f"reason_method: {out.attrs['reason_method']}")
if schema and schema.get("threshold") is not None:
    print(f"yes/no cut-off = {schema['threshold']}")
# keep the user's original columns next to the predictions (including ones the model ignored)
pred_cols = [c for c in out.columns if c.startswith(("prediction", "reason_"))]
result = pd.concat([df.reset_index(drop=True), out[pred_cols].reset_index(drop=True)], axis=1)
result.to_csv(args.output, index=False)
print(f"Wrote {len(result)} predictions to {args.output}")
print(result[pred_cols].head().to_string())
