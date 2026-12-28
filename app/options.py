"""
Every option the UI shows, with plain-English help text.

The UI builds its whole form from this file (GET /api/options), so the form and the
pipeline can never get out of sync. Each field key is a dotted path into params.yaml,
e.g. "preprocess.numeric_imputation".

Field types: select, bool, number, text, column, columns, multiselect, json
  column + nullable -> a drop-down of the dataset's columns with a "(none)" choice
  choices          -> list of {value, label, help}
  choices_by_task  -> {"classification": [...], "regression": [...]}
  tasks            -> field is only shown for these tasks
  show_if          -> field is only shown when another field has a given value
  advanced         -> hidden behind "Show advanced options"
"""
import sys
from pathlib import Path

TASK_GUIDE = {
    "classification": {
        "title": "Classification: predict a category",
        "summary": "The answer is one of a fixed set of labels.",
        "examples": [
            "Will this customer leave? (yes / no)",
            "Is this transaction fraud? (fraud / not fraud)",
            "Which plan will they buy? (basic / pro / enterprise)",
            "Is this email spam? (spam / not spam)",
        ],
        "output": "A label for each row, plus a confidence score from 0 to 1 "
                  "(e.g. 'yes' with 87% confidence).",
        "how_to_spot": "The column you want to predict contains words or a small set of codes "
                       "like 0/1, yes/no, A/B/C.",
    },
    "regression": {
        "title": "Regression: predict a number",
        "summary": "The answer is a number that can take many values.",
        "examples": [
            "What will this house sell for? (₹52.3 lakh)",
            "How many units will we sell next month? (1,240)",
            "How long will delivery take? (3.6 days)",
            "What salary fits this profile? (₹9.2 LPA)",
        ],
        "output": "A number for each row (e.g. 52.3).",
        "how_to_spot": "The column you want to predict holds amounts, counts, prices or "
                       "measurements, where 'close' is better than 'far'.",
    },
    "forecast": {
        "title": "Forecast: predict the next values over time",
        "summary": "Your rows are measurements over time; you want the coming days / weeks / months.",
        "examples": [
            "Daily sales per shop for the next 14 days",
            "Electricity use per hour for tomorrow",
            "Monthly sign-ups for the next quarter",
            "Weekly demand per product",
        ],
        "output": "A forecast for each future step, with an 80% range (likely low to likely high).",
        "how_to_spot": "One column is a date or time, and the column to predict is a number measured at each time.",
    },
}

# ---------------------------------------------------------------- choices
MODELS = {
    "classification": [
        {"value": "lr", "label": "Logistic Regression", "speed": "fast",
         "help": "Simple and easy to explain. Draws a straight dividing line. A great baseline - always include it."},
        {"value": "dt", "label": "Decision Tree", "speed": "fast",
         "help": "A flowchart of yes/no questions. Easy to understand, but on its own often memorises the data."},
        {"value": "rf", "label": "Random Forest", "speed": "medium",
         "help": "Hundreds of decision trees vote together. Strong, reliable and needs little tuning."},
        {"value": "et", "label": "Extra Trees", "speed": "fast",
         "help": "Like Random Forest but more random and faster. Often scores about the same."},
        {"value": "lightgbm", "label": "LightGBM", "speed": "fast",
         "help": "Trees built one after another, each fixing the last one's mistakes. Usually the most accurate on table data."},
        {"value": "gbc", "label": "Gradient Boosting", "speed": "slow",
         "help": "Scikit-learn's boosting. Accurate but slower than LightGBM."},
        {"value": "ada", "label": "AdaBoost", "speed": "medium",
         "help": "An older boosting method. Focuses on the rows it got wrong before."},
        {"value": "knn", "label": "K-Nearest Neighbours", "speed": "medium",
         "help": "Looks at the most similar past rows and copies their answer. Good for small data; slow on big data."},
        {"value": "nb", "label": "Naive Bayes", "speed": "fast",
         "help": "Very fast probability-based model. Good quick baseline, especially for text-like data."},
        {"value": "svm", "label": "SVM (linear)", "speed": "fast",
         "help": "Finds the widest gap between classes. Good when you have many columns."},
        {"value": "rbfsvm", "label": "SVM (curved)", "speed": "slow",
         "help": "Like SVM but can draw curved boundaries. Slow above ~10,000 rows."},
        {"value": "ridge", "label": "Ridge Classifier", "speed": "fast",
         "help": "A fast linear model. Gives labels but no confidence score."},
        {"value": "lda", "label": "Linear Discriminant Analysis", "speed": "fast",
         "help": "A classic statistics model. Fast; works best when numbers are bell-shaped."},
        {"value": "qda", "label": "Quadratic Discriminant Analysis", "speed": "fast",
         "help": "Like LDA but with curved boundaries."},
        {"value": "mlp", "label": "Neural Network", "speed": "slow",
         "help": "A small neural network. Rarely beats LightGBM on table data, and slower."},
        {"value": "dummy", "label": "Dummy (always guesses the most common answer)", "speed": "fast",
         "help": "Not a real model - a reference point. Your real models must beat this one."},
    ],
    "regression": [
        {"value": "lr", "label": "Linear Regression", "speed": "fast",
         "help": "Fits a straight line. Simple, explainable baseline."},
        {"value": "ridge", "label": "Ridge Regression", "speed": "fast",
         "help": "Linear regression that stays calm when columns are related to each other."},
        {"value": "lasso", "label": "Lasso Regression", "speed": "fast",
         "help": "Linear regression that switches off useless columns automatically."},
        {"value": "en", "label": "Elastic Net", "speed": "fast",
         "help": "A mix of Ridge and Lasso."},
        {"value": "huber", "label": "Huber Regressor", "speed": "fast",
         "help": "A linear model that is not thrown off by a few extreme values."},
        {"value": "br", "label": "Bayesian Ridge", "speed": "fast",
         "help": "Ridge with built-in uncertainty. Stable on small data."},
        {"value": "dt", "label": "Decision Tree", "speed": "fast",
         "help": "A flowchart of questions. Easy to read; tends to memorise on its own."},
        {"value": "rf", "label": "Random Forest", "speed": "medium",
         "help": "Many trees averaged together. Strong and reliable."},
        {"value": "et", "label": "Extra Trees", "speed": "fast",
         "help": "Like Random Forest, more random and faster."},
        {"value": "lightgbm", "label": "LightGBM", "speed": "fast",
         "help": "Boosted trees. Usually the most accurate on table data."},
        {"value": "gbr", "label": "Gradient Boosting", "speed": "slow",
         "help": "Scikit-learn's boosting. Accurate but slower."},
        {"value": "ada", "label": "AdaBoost", "speed": "medium",
         "help": "An older boosting method."},
        {"value": "knn", "label": "K-Nearest Neighbours", "speed": "medium",
         "help": "Averages the most similar past rows. Good for small data."},
        {"value": "svm", "label": "Support Vector Regression", "speed": "slow",
         "help": "Good on small data with curved patterns. Slow on big data."},
        {"value": "mlp", "label": "Neural Network", "speed": "slow",
         "help": "A small neural network. Rarely needed for table data."},
        {"value": "dummy", "label": "Dummy (always predicts the average)", "speed": "fast",
         "help": "A reference point. Your real models must beat this."},
    ],
}

METRICS = {
    "forecast": [
        {"value": "MASE", "label": "MASE (vs repeating the last season)", "higher_is_better": False,
         "help": "Each series' misses compared with how wrong 'repeat the value from one season earlier' was in that "
                 "series' own history, averaged over series. Below 1 = better than that simple rule. Works across "
                 "series of any size. Recommended."},
        {"value": "MAE", "label": "Average miss (MAE)", "higher_is_better": False,
         "help": "Average size of the miss in the target's unit. Big series count more."},
        {"value": "RMSE", "label": "Avoid big misses (RMSE)", "higher_is_better": False,
         "help": "Like MAE, but big misses count much more."},
        {"value": "MAPE", "label": "Miss in percent (MAPE)", "higher_is_better": False,
         "help": "Average miss as a % of the real value. Not for values near 0."},
        {"value": "RMSLE", "label": "Miss on a log scale (RMSLE)", "higher_is_better": False,
         "help": "Like percent errors but works with zeros; small and big series count alike. Used by many sales competitions."},
        {"value": "WQL", "label": "Quality of the range (WQL)", "higher_is_better": False,
         "help": "Scores the whole likely-low-to-high range, not just the middle value. For planning stock or capacity."},
    ],
    "classification": [
        {"value": "F1", "label": "F1 score", "higher_is_better": True,
         "help": "Balances 'catching the real cases' and 'not raising false alarms'. "
                 "Best default when one answer is much rarer than the other (fraud, churn, disease)."},
        {"value": "Macro F1", "label": "Macro F1 (every answer counts the same)", "higher_is_better": True,
         "help": "F1 worked out for each answer separately, then averaged with equal weight, so a rare answer "
                 "counts as much as a common one. Best for 3+ answers when the rare ones matter. (Plain F1 with "
                 "3+ answers weights each answer by how common it is.)"},
        {"value": "Accuracy", "label": "Accuracy", "higher_is_better": True,
         "help": "Percent of predictions that are right. Only fair when the answers are roughly balanced "
                 "(e.g. 50/50). With 95% 'no', a model that always says 'no' gets 95% and is useless."},
        {"value": "AUC", "label": "AUC", "higher_is_better": True,
         "help": "How well the model ranks real cases above non-cases (0.5 = coin flip, 1.0 = perfect). "
                 "Good when you will use the confidence score to set your own cut-off."},
        {"value": "Recall", "label": "Recall (catch rate)", "higher_is_better": True,
         "help": "Of all the real cases, how many did we catch? Choose this when MISSING a case is costly: "
                 "fraud, cancer, machine failure."},
        {"value": "Prec.", "label": "Precision (alarm accuracy)", "higher_is_better": True,
         "help": "Of everything we flagged, how much was right? Choose this when FALSE ALARMS are costly: "
                 "blocking a good customer, deleting a real email."},
        {"value": "MCC", "label": "MCC", "higher_is_better": True,
         "help": "A strict all-round score from -1 to 1. Very honest on imbalanced data."},
        {"value": "Kappa", "label": "Kappa", "higher_is_better": True,
         "help": "Accuracy corrected for lucky guessing."},
    ],
    "regression": [
        {"value": "MAE", "label": "MAE (average error)", "higher_is_better": False,
         "help": "Average size of the mistake, in the same unit as your target "
                 "('off by ₹2.1 lakh on average'). Easiest to explain; not upset by a few crazy values."},
        {"value": "RMSE", "label": "RMSE", "higher_is_better": False,
         "help": "Like MAE but big mistakes count much more. Choose it when one big miss is worse than many small ones."},
        {"value": "R2", "label": "R² (how much is explained)", "higher_is_better": True,
         "help": "From 0 to 1: how much of the ups and downs the model explains. 1 = perfect, 0 = no better than guessing the average."},
        {"value": "MAPE", "label": "MAPE (% error)", "higher_is_better": False,
         "help": "Average mistake as a percentage ('5% off'). Nice for business reports; breaks when real values are near 0."},
        {"value": "RMSLE", "label": "RMSLE", "higher_is_better": False,
         "help": "Error on a log scale - cares about % difference. Use when values range from tiny to huge (₹1k to ₹1 crore)."},
        {"value": "MSE", "label": "MSE", "higher_is_better": False,
         "help": "RMSE squared. Rarely useful to read directly."},
    ],
}

PLOTS = {
    "classification": [
        {"value": "feature", "label": "Feature importance",
         "help": "Which columns the model relied on most. Answers 'why does it predict this?'"},
        {"value": "confusion_matrix", "label": "Confusion matrix",
         "help": "A grid of right vs wrong answers per class. Shows exactly what gets mixed up."},
        {"value": "auc", "label": "ROC curve",
         "help": "Trade-off between catching cases and false alarms at every cut-off."},
        {"value": "pr", "label": "Precision-Recall curve",
         "help": "Like ROC but more honest when the positive class is rare (fraud)."},
        {"value": "threshold", "label": "Threshold chart",
         "help": "How scores change if you move the yes/no cut-off from 50%. Two-class problems only."},
        {"value": "class_report", "label": "Class report",
         "help": "Precision, recall and F1 for every class as a colour grid."},
        {"value": "calibration", "label": "Calibration",
         "help": "Can you trust the confidence numbers? A '70%' should be right 70% of the time."},
        {"value": "learning", "label": "Learning curve",
         "help": "Would more data help? If the lines are still rising, yes."},
        {"value": "decision_boundary", "label": "Decision boundary",
         "help": "A 2-D picture of how the model separates the classes."},
    ],
    "regression": [
        {"value": "residuals", "label": "Residuals",
         "help": "Mistakes vs predictions. A random cloud is good; a pattern means the model is missing something."},
        {"value": "error", "label": "Predicted vs actual",
         "help": "Each dot is a row. The closer to the diagonal line, the better."},
        {"value": "feature", "label": "Feature importance",
         "help": "Which columns matter most for the prediction."},
        {"value": "learning", "label": "Learning curve",
         "help": "Would more data help?"},
        {"value": "cooks", "label": "Cook's distance",
         "help": "Finds unusual rows that pull the model a lot - possible data errors."},
    ],
}

FORECAST_MODELS = [
    {"value": "seasonal_naive", "label": "Repeat the last season", "speed": "fast",
     "help": "Next Monday = last Monday. The yardstick every model should beat."},
    {"value": "naive", "label": "Repeat the last value", "speed": "fast", "help": "Simplest possible forecast."},
    {"value": "ets", "label": "Exponential smoothing (ETS)", "speed": "fast",
     "help": "Classic: level, trend and season, fitted per series. Strong on clean, regular data."},
    {"value": "theta", "label": "Theta", "speed": "fast", "help": "Classic, robust on monthly / yearly data."},
    {"value": "arima", "label": "ARIMA", "speed": "medium", "help": "Classic statistics; slow with many series."},
    {"value": "lightgbm", "label": "LightGBM on past values", "speed": "fast",
     "help": "Machine learning on lags and dates, learns across all series. Good with many series and covariates."},
    {"value": "direct_lightgbm", "label": "LightGBM, one model per step", "speed": "medium",
     "help": "Like the above, avoids errors piling up over long horizons."},
    {"value": "auto_ces", "label": "Complex exponential smoothing", "speed": "fast",
     "help": "Classic; handles changing seasonal patterns."},
    {"value": "dynamic_theta", "label": "Dynamic optimized Theta", "speed": "fast",
     "help": "The strongest Theta variant in forecasting competitions."},
    {"value": "npts", "label": "NPTS", "speed": "fast",
     "help": "Forecasts by sampling similar past moments; honest ranges, no assumptions."},
    {"value": "croston", "label": "Croston (many zeros)", "speed": "fast",
     "help": "For demand that is often 0 (spare parts, rare products)."},
    {"value": "adida", "label": "ADIDA (many zeros)", "speed": "fast", "help": "Intermittent demand, by grouping periods."},
    {"value": "imapa", "label": "IMAPA (many zeros)", "speed": "fast", "help": "Intermittent demand, several groupings averaged."},
    {"value": "per_step_lightgbm", "label": "LightGBM per step", "speed": "medium",
     "help": "One LightGBM per step ahead; uses covariates well."},
    {"value": "deepar", "label": "DeepAR (neural network)", "speed": "slow",
     "help": "Trained on your data; needs many series to shine."},
    {"value": "tft", "label": "Temporal Fusion Transformer", "speed": "slow",
     "help": "Neural network trained on your data; strong with many series and covariates."},
    {"value": "patchtst", "label": "PatchTST", "speed": "slow",
     "help": "Transformer trained on your data, reads the history in patches. Good on long, regular series."},
    {"value": "tide", "label": "TiDE", "speed": "medium",
     "help": "Fast neural network trained on your data; handles covariates."},
    {"value": "dlinear", "label": "DLinear", "speed": "fast",
     "help": "Splits trend and season, then a linear model; a surprisingly strong neural baseline."},
    {"value": "feedforward", "label": "Simple feed-forward network", "speed": "medium",
     "help": "Small neural network on the recent history."},
    {"value": "wavenet", "label": "WaveNet", "speed": "slow", "help": "Neural network trained on your data."},
    {"value": "toto2_small", "label": "Toto 2 small (Datadog)", "speed": "fast",
     "help": "Zero-shot foundation model (22M), built for operations / monitoring data."},
    {"value": "toto2", "label": "Toto 2 (Datadog)", "speed": "medium", "help": "Larger zero-shot Toto (313M)."},
    {"value": "chronos_bolt_tiny", "label": "Chronos-Bolt tiny (Amazon)", "speed": "fast",
     "help": "Zero-shot foundation model, 9M parameters. Very fast on CPU."},
    {"value": "chronos_bolt_small", "label": "Chronos-Bolt small (Amazon)", "speed": "fast",
     "help": "Zero-shot foundation model, 48M parameters. Good default; fast on CPU."},
    {"value": "chronos_bolt_base", "label": "Chronos-Bolt base (Amazon)", "speed": "medium",
     "help": "Zero-shot foundation model, 205M parameters. More accurate, slower."},
    {"value": "chronos2_small", "label": "Chronos-2 small (Amazon)", "speed": "medium",
     "help": "Newer zero-shot model that also uses covariates and related series."},
    {"value": "chronos2", "label": "Chronos-2 (Amazon)", "speed": "slow",
     "help": "Largest Chronos-2; best with a GPU."},
    {"value": "timesfm3", "label": "TimesFM 3 (Google) - non-commercial use only", "speed": "medium",
     "help": "Zero-shot foundation model, 330M parameters, uses covariates natively. Top of the public "
             "benchmarks in 2026. ~1.3 GB download. Its weights are licensed by Google for non-commercial, "
             "non-production use only (testing, research, learning): don't use it for paid work or a live "
             "system. Not chosen unless you tick it."},
]

# ---------------------------------------------------------------- form
SECTIONS = [
    {
        "key": "base",
        "title": "1. What do you want to predict?",
        "intro": "Pick the column to predict. We suggest the problem type from that column, and you can change it.",
        "fields": [
            {"key": "data.target", "type": "column", "label": "Column to predict (target)",
             "help": "The answer you want the model to learn, e.g. 'churn', 'price', 'is_fraud'."},
            {"key": "base.task", "type": "select", "label": "Problem type", "default": "classification",
             "help": "Classification = predict a category (yes/no, A/B/C). Regression = predict a number (price, count).",
             "choices": [
                 {"value": "classification", "label": "Classification (category)",
                  "help": "e.g. will the customer leave: yes / no"},
                 {"value": "regression", "label": "Regression (number)",
                  "help": "e.g. house price: ₹52.3 lakh"}]},
            {"key": "data.drop_columns", "type": "columns", "label": "Columns to ignore", "default": [],
             "help": "Remove ID numbers, names, phone numbers, and anything you only know AFTER the answer "
                     "(it would let the model cheat). Columns that look like IDs are pre-ticked."},
        ],
    },
    {
        "key": "data",
        "tasks": ["classification", "regression"],
        "title": "2. Data split",
        "intro": "Part of the data is locked away as a 'final exam'. The model never sees it while learning.",
        "fields": [
            {"key": "data.test_size", "type": "number", "label": "Test set size", "default": 0.2,
             "min": 0.05, "max": 0.5, "step": 0.05, "format": "percent",
             "help": "Share of rows kept for the final exam. 20% is normal. Use 25-30% for small data, 10% for very large data."},
            {"key": "data.stratify", "type": "bool", "label": "Keep class balance in the split", "default": True,
             "tasks": ["classification"],
             "help": "Makes sure the exam has the same mix of answers as the training data. Keep this on."},
            {"key": "data.drop_ids", "type": "bool", "label": "Leave out ID columns", "default": True,
             "help": "Columns that identify a row instead of describing it (customer_id, order codes, emails). "
                     "As inputs, the model would memorise them: great scores in training, bad predictions in real "
                     "life. Same rule as the columns we pre-ignore after upload. Keep this on."},
            {"key": "data.drop_duplicates", "type": "bool", "label": "Remove duplicate rows", "default": True,
             "help": "Exact copies can land in both training and exam and make scores look better than they are."},
            {"key": "data.split", "type": "select", "label": "How to pick the exam rows", "default": "random",
             "help": "Random is fine when every row is a different, independent case. If not, the exam "
                     "becomes too easy and the score looks better than it really is.",
             "choices": [
                 {"value": "random", "label": "Random rows",
                  "help": "Each row is a separate case (one row per customer, one row per house)."},
                 {"value": "group", "label": "Keep each group together (e.g. per customer)",
                  "help": "Your file has several rows for the same customer / patient / shop. All rows of one "
                          "group go to training OR to the exam, never both - otherwise the model is tested on "
                          "people it already knows."},
                 {"value": "time", "label": "Oldest rows train, newest rows test",
                  "help": "Your rows happen over time (sales, fraud, sign-ups). The model learns from the past "
                          "and is tested on the most recent rows, exactly like it will be used."}]},
            {"key": "data.group_column", "type": "column", "nullable": True, "label": "Group column",
             "show_if": {"data.split": "group"},
             "help": "The column that says which rows belong together, e.g. customer_id. "
                     "It is used for splitting only, not as an input to the model."},
            {"key": "data.time_column", "type": "column", "nullable": True, "label": "Date / time column",
             "show_if": {"data.split": "time"},
             "help": "A date (2024-03-01), date-time, or number like a year. Used to order the rows, "
                     "not as an input to the model."},
            {"key": "data.dayfirst", "type": "bool", "label": "Dates are written day first (31/12/2024)",
             "default": False, "advanced": True, "show_if": {"data.split": "time"},
             "help": "Only matters for dates like 03/04/2024: ticked = 3 April, not ticked = 4 March (US order). "
                     "Dates in several formats in one column are read anyway; if more than 5% still can't be read, "
                     "the run stops and shows examples instead of quietly dropping rows."},
            {"key": "data.leakage_check", "type": "select", "label": "Check for answer-revealing columns",
             "default": "warn",
             "help": "Some columns are only known AFTER the outcome (e.g. 'refund_amount' when predicting fraud). "
                     "They make the score look amazing and the model useless in real life. We test every column "
                     "on its own: one that almost perfectly predicts the answer is suspicious.",
             "choices": [
                 {"value": "warn", "label": "Warn me (recommended)", "help": "Train as normal, show a warning."},
                 {"value": "drop", "label": "Remove them automatically",
                  "help": "Suspicious columns are dropped before training."},
                 {"value": "off", "label": "Don't check", "help": "Skip the check."}]},
            {"key": "data.leakage_threshold", "type": "number", "label": "Suspicion level", "default": 0.98,
             "min": 0.6, "max": 1, "step": 0.01, "advanced": True, "show_if": {"data.leakage_check": ["warn", "drop"]},
             "help": "A column is flagged when it alone scores at least this (AUC for categories, R² for numbers). "
                     "0.98 rarely flags honest columns (strong honest ones, like the best credit-card fraud signals, reach about 0.95); real leaks usually score 0.99 or more."},
            {"key": "data.free_text", "type": "select", "label": "Columns with sentences (comments, notes)",
             "default": "drop",
             "help": "Columns where almost every row is a different sentence, like a complaint or a description. "
                     "Treated as categories they turn into thousands of one-off values the model can't learn from.",
             "choices": [
                 {"value": "drop", "label": "Remove them (recommended)",
                  "help": "Safe and fast. You'll see which columns were removed in the results."},
                 {"value": "use", "label": "Turn them into word counts",
                  "help": "Each word becomes a column (TF-IDF). Can help when the words matter, e.g. 'refund' in "
                          "a complaint. Slower, and needs enough rows."},
                 {"value": "keep", "label": "Treat them as categories", "help": "The old behaviour; rarely useful."}]},
            {"key": "data.sensitive_columns", "type": "column_list", "label": "Check fairness for these columns",
             "default": [],
             "help": "e.g. gender, age, region. After training, the exam scores are shown per group (how often each "
                     "group is flagged, how many real cases are caught) with a warning on big gaps. The column is "
                     "still a model input unless you also ignore it in step 1; ignoring it does not remove bias by "
                     "itself, because other columns can stand in for it."},
            {"key": "data.sample_rows", "type": "number", "label": "Quick look: use only this many rows",
             "nullable": True, "default": None, "min": 100, "step": 100,
             "help": "Empty = use every row. On big files (100,000+ rows) try 20000 first: you get a rough "
                     "answer in minutes, see which models are worth it, then run again on everything."},
            {"key": "base.random_state", "type": "number", "label": "Random seed", "default": 42,
             "step": 1, "advanced": True,
             "help": "Any number. The same number gives the same results every time, so runs are comparable."},
        ],
    },
    {
        "key": "preprocess",
        "tasks": ["classification", "regression"],
        "title": "3. Data cleaning",
        "intro": "How to fix gaps and prepare the columns. The defaults work for most data.",
        "fields": [
            {"key": "preprocess.numeric_imputation", "type": "select", "label": "Fill missing numbers with",
             "default": "median",
             "help": "Models can't handle empty cells, so we fill them.",
             "choices": [
                 {"value": "median", "label": "Median (middle value)",
                  "help": "Safest choice. Not affected by extreme values like a few huge salaries."},
                 {"value": "mean", "label": "Mean (average)",
                  "help": "Good when the numbers are evenly spread without extremes."},
                 {"value": "mode", "label": "Most common value",
                  "help": "For number codes such as ratings 1-5."},
                 {"value": "knn", "label": "Copy from similar rows",
                  "help": "Looks at the 5 most similar rows. Smarter but slower."},
                 {"value": "zero", "label": "Zero",
                  "help": "When empty really means 0 (e.g. 'number of complaints')."},
                 {"value": "drop", "label": "Remove those rows",
                  "help": "Only if very few rows have gaps."}]},
            {"key": "preprocess.categorical_imputation", "type": "select", "label": "Fill missing text values with",
             "default": "mode",
             "choices": [
                 {"value": "mode", "label": "Most common value", "help": "Good default."},
                 {"value": "unknown", "label": "The word 'unknown'",
                  "help": "When a missing answer itself means something (customer skipped the question)."},
                 {"value": "drop", "label": "Remove those rows", "help": "Only if very few rows have gaps."}]},
            {"key": "preprocess.imputation_type", "type": "select", "label": "Filling method",
             "default": "simple", "advanced": True,
             "choices": [
                 {"value": "simple", "label": "Simple (each column on its own)", "help": "Fast, usually enough."},
                 {"value": "iterative", "label": "Iterative (predict gaps from other columns)",
                  "help": "Better when more than ~10% is missing and columns are related. Slower."}]},
            {"key": "preprocess.normalize", "type": "bool", "label": "Scale numbers to a similar range",
             "default": True,
             "help": "Stops a big-number column (salary in lakhs) from drowning out a small one (age). "
                     "Needed by linear, KNN and SVM models; harmless for tree models. Keep it on."},
            {"key": "preprocess.normalize_method", "type": "select", "label": "Scaling method",
             "default": "zscore", "show_if": {"preprocess.normalize": True},
             "choices": [
                 {"value": "zscore", "label": "Standard (z-score)", "help": "Good default."},
                 {"value": "robust", "label": "Robust",
                  "help": "Best when columns have extreme values (amounts, incomes)."},
                 {"value": "minmax", "label": "0 to 1", "help": "Good for KNN and neural networks."},
                 {"value": "maxabs", "label": "-1 to 1", "help": "Keeps zeros as zeros; for mostly-empty data."}]},
            {"key": "preprocess.fix_imbalance", "type": "bool", "label": "Balance rare classes",
             "default": False, "tasks": ["classification"],
             "help": "Turn on when one answer is rare (e.g. under 20% 'fraud'). Creates extra examples of the rare "
                     "class during training only - the exam data is never changed."},
            {"key": "preprocess.fix_imbalance_method", "type": "select", "label": "Balancing method",
             "default": "SMOTE", "tasks": ["classification"], "show_if": {"preprocess.fix_imbalance": True},
             "choices": [
                 {"value": "SMOTE", "label": "SMOTE (create similar new rows)", "help": "Best general choice."},
                 {"value": "RandomOverSampler", "label": "Copy rare rows", "help": "Simple; can over-learn those rows."},
                 {"value": "RandomUnderSampler", "label": "Remove common rows",
                  "help": "Fast for huge data, but throws data away."},
                 {"value": "ADASYN", "label": "ADASYN", "help": "Like SMOTE, focusing on the hardest cases."}]},
            {"key": "preprocess.transformation", "type": "bool", "label": "Reshape skewed columns",
             "default": False, "advanced": True,
             "help": "Makes long-tailed columns (income, amount, views) more bell-shaped. Helps linear and KNN models."},
            {"key": "preprocess.transformation_method", "type": "select", "label": "Reshape method",
             "default": "yeo-johnson", "advanced": True, "show_if": {"preprocess.transformation": True},
             "choices": [
                 {"value": "yeo-johnson", "label": "Yeo-Johnson", "help": "Gentle; works with negative numbers."},
                 {"value": "quantile", "label": "Quantile", "help": "Strong; forces a bell shape."}]},
            {"key": "preprocess.transform_target", "type": "bool", "label": "Reshape the target column",
             "default": False, "tasks": ["regression"], "advanced": True,
             "help": "For skewed targets like prices or sales with a few very large values. Predictions still come "
                     "back in normal units."},
            {"key": "preprocess.remove_outliers", "type": "bool", "label": "Remove unusual rows from training",
             "default": False, "advanced": True,
             "help": "Drops rows whose inputs look strange (e.g. area typed with extra zeros). Don't use it for fraud "
                     "detection - the unusual rows are what you are looking for!"},
            {"key": "preprocess.outliers_threshold", "type": "number", "label": "Share of rows to remove",
             "default": 0.05, "min": 0.01, "max": 0.2, "step": 0.01, "format": "percent", "advanced": True,
             "show_if": {"preprocess.remove_outliers": True},
             "help": "Start small: 1-2%."},
            {"key": "preprocess.max_encoding_ohe", "type": "number", "label": "Max categories for one-hot",
             "default": 25, "min": 2, "max": 200, "step": 1, "advanced": True,
             "help": "Text columns with up to this many different values become yes/no columns. Columns with more "
                     "(like city names) are turned into a single number instead."},
            {"key": "preprocess.remove_multicollinearity", "type": "bool", "label": "Remove near-duplicate columns",
             "default": False, "advanced": True,
             "help": "If two columns say almost the same thing (area in sq ft and sq m), keep only one."},
            {"key": "preprocess.multicollinearity_threshold", "type": "number", "label": "Similarity limit",
             "default": 0.9, "min": 0.5, "max": 0.99, "step": 0.01, "advanced": True,
             "show_if": {"preprocess.remove_multicollinearity": True},
             "help": "How alike two columns must be before one is dropped. 0.9 = 90%."},
            {"key": "preprocess.polynomial_features", "type": "bool", "label": "Create combination columns",
             "default": False, "advanced": True,
             "help": "Adds products like area × bedrooms so simple models can learn curves. Can't be combined with "
                     "'Keep only the best columns' or 'Remove unusual rows'."},
            {"key": "preprocess.feature_selection", "type": "bool", "label": "Keep only the best columns",
             "default": False, "advanced": True,
             "help": "Useful with 50+ columns: drops weak ones, trains faster and over-learns less."},
            {"key": "preprocess.n_features_to_select", "type": "number", "label": "Share of columns to keep",
             "default": 0.5, "min": 0.1, "max": 1, "step": 0.05, "format": "percent", "advanced": True,
             "show_if": {"preprocess.feature_selection": True}},
            {"key": "preprocess.pca", "type": "bool", "label": "Compress columns (PCA)",
             "default": False, "advanced": True,
             "help": "Squeezes hundreds of related number columns into fewer. You lose readable column names."},
            {"key": "preprocess.extra", "type": "json", "label": "Extra PyCaret setup options (JSON)",
             "default": {}, "advanced": True,
             "help": 'For experts: any other PyCaret setup() option, e.g. {"categorical_features": ["pincode"]}.'},
        ],
    },
    {
        "key": "compare",
        "tasks": ["classification", "regression"],
        "title": "4. Models and score",
        "intro": "Choose which models compete and which score decides the winner.",
        "fields": [
            {"key": "compare.sort_metric", "type": "select", "label": "Score that picks the winner",
             "default_by_task": {"classification": "F1", "regression": "MAE"},
             "choices_by_task": METRICS,
             "help": "The most important choice. Pick the one that matches what a mistake costs in your business."},
            {"key": "compare.models", "type": "multiselect", "label": "Models to try",
             "default_by_task": {"classification": ["lr", "dt", "rf", "et", "lightgbm"],
                                 "regression": ["lr", "ridge", "lasso", "rf", "et", "lightgbm"]},
             "choices_by_task": MODELS,
             "help": "Every ticked model is trained and scored. More models = longer wait. "
                     "Untick everything to try ALL models."},
            {"key": "compare.model_params", "type": "model_params", "label": "Model settings (optional)",
             "default": {},
             "help": "Fix settings like number of trees or tree depth for individual models. "
                     "Off by default - built-in settings work well for most data."},
            {"key": "compare.fold", "type": "number", "label": "Cross-validation folds", "default": 5,
             "min": 2, "max": 10, "step": 1,
             "help": "Each model is trained this many times on different slices and the scores are averaged. "
                     "5 is normal. 10 for small data (under 1,000 rows), 3 for big data or to save time."},
            {"key": "compare.budget_time", "type": "number", "label": "Time limit for comparing (minutes)",
             "default": None, "min": 1, "max": 600, "step": 1, "advanced": True, "nullable": True,
             "help": "Stop trying more models after this many minutes. Leave empty for no limit."},
        ],
    },
    {
        "key": "tune",
        "tasks": ["classification", "regression"],
        "title": "5. Fine-tuning",
        "intro": "After a winner is found, try different settings for it to squeeze out a better score.",
        "fields": [
            {"key": "tune.enabled", "type": "bool", "label": "Fine-tune the winner", "default": True,
             "help": "Usually improves the score a little. If tuning makes it worse, the original is kept."},
            {"key": "tune.n_iter", "type": "number", "label": "Number of tries", "default": 20,
             "min": 5, "max": 200, "step": 5, "show_if": {"tune.enabled": True},
             "help": "How many setting combinations to test per model. 20 is a good balance; 50+ for a final model."},
            {"key": "tune.top_n", "type": "number", "label": "How many top models to fine-tune", "default": 1,
             "min": 1, "max": 5, "step": 1, "show_if": {"tune.enabled": True},
             "help": "1 = only the winner. When the top models score almost the same, the runner-up can win "
                     "after tuning, so 2-3 is worth it. Each extra model takes as long again."},
            {"key": "tune.time_limit", "type": "number", "label": "Time limit for fine-tuning (minutes)",
             "nullable": True, "default": None, "min": 1, "step": 1, "show_if": {"tune.enabled": True},
             "help": "Empty = no limit. With a limit, fewer tries are done (estimated from how long each model "
                     "took to train) and models that don't fit are skipped."},
            {"key": "tune.search_library", "type": "select", "label": "Search engine", "default": "scikit-learn",
             "advanced": True, "show_if": {"tune.enabled": True},
             "choices": [
                 {"value": "scikit-learn", "label": "Scikit-learn (random search)", "help": "Standard, always available."},
                 {"value": "optuna", "label": "Optuna (smart search)",
                  "help": "Learns from earlier tries; often better. Needs: uv add optuna"}]},
            {"key": "tune.custom_grid", "type": "json", "label": "Custom search space (JSON)",
             "default": None, "advanced": True, "show_if": {"tune.enabled": True},
             "help": 'For experts, with ONE model selected. e.g. {"max_depth": [3, 5, 8], "n_estimators": [100, 300]}'},
        ],
    },
    {
        "key": "ensemble",
        "tasks": ["classification", "regression"],
        "title": "6. Team-up (ensemble)",
        "intro": "Optionally combine the top models into one team. Often a small boost; harder to explain.",
        "fields": [
            {"key": "ensemble.method", "type": "select", "label": "Combine models", "default": "none",
             "choices": [
                 {"value": "none", "label": "No - use the single best model", "help": "Simplest and easiest to explain."},
                 {"value": "blend", "label": "Blend (average the top models)",
                  "help": "Each top model votes; the answers are averaged."},
                 {"value": "stack", "label": "Stack (a referee model combines them)",
                  "help": "A small model learns how much to trust each top model. Often the strongest."},
                 {"value": "bagging", "label": "Bagging (many copies of the winner)",
                  "help": "Makes a shaky model (decision tree, KNN) steadier."},
                 {"value": "boosting", "label": "Boosting (copies that fix each other)",
                  "help": "Strengthens a weak model. Not for LightGBM, which already boosts."}]},
            {"key": "ensemble.top_n", "type": "number", "label": "How many top models to combine", "default": 3,
             "min": 2, "max": 6, "step": 1, "show_if": {"ensemble.method": ["blend", "stack"]}},
        ],
    },
    {
        "key": "threshold",
        "title": "7. Yes / no cut-off",
        "intro": "A two-answer model gives each row a chance (e.g. 30% fraud). The cut-off decides from what "
                 "chance we say 'yes'. 50% is often wrong when 'yes' is rare.",
        "tasks": ["classification"],
        "fields": [
            {"key": "threshold.optimize", "type": "bool", "label": "Find the best cut-off", "default": True,
             "tasks": ["classification"],
             "help": "Tries every cut-off from 1% to 99% on the training data (never the exam). The best one is used "
                     "only if a cut-off chosen on half of the training rows also beats 50% on the other half, in 8 "
                     "of 10 tries, and the model beats guessing; otherwise 50% stays. Only for two-answer problems."},
            {"key": "threshold.metric", "type": "select", "label": "What matters more?", "default": "auto",
             "tasks": ["classification"], "show_if": {"threshold.optimize": True},
             "choices": [
                 {"value": "auto", "label": "Follow the score that picks the winner",
                  "help": "Recall → missing a case is worse, Precision → false alarms are worse, otherwise balanced."},
                 {"value": "F1", "label": "Balanced", "help": "Missing a case and a false alarm are about equally bad."},
                 {"value": "F2", "label": "Missing a real case is worse",
                  "help": "e.g. fraud, disease, machine failure: catch more, accept more false alarms."},
                 {"value": "F0.5", "label": "A false alarm is worse",
                  "help": "e.g. blocking a good customer: flag fewer, but be right more often."},
                 {"value": "MCC", "label": "Strict all-round (MCC)", "help": "Honest on very imbalanced data."},
                 {"value": "Balanced Accuracy", "label": "Equal weight to both answers",
                  "help": "Average of the catch rate for 'yes' and for 'no'."}]},
            {"key": "threshold.value", "type": "number", "label": "Or set the cut-off yourself", "nullable": True,
             "min": 0.01, "max": 0.99, "step": 0.01, "advanced": True, "tasks": ["classification"],
             "help": "e.g. 0.3 = say 'yes' from 30% chance. Empty = use the search above."},
        ],
    },
    {
        "key": "reports",
        "tasks": ["classification", "regression"],
        "title": "8. Charts",
        "intro": "Charts to draw for the final model. Unavailable charts for a model are skipped automatically.",
        "fields": [
            {"key": "reports.plots", "type": "multiselect", "label": "Charts",
             "default_by_task": {"classification": ["feature", "confusion_matrix", "auc"],
                                 "regression": ["error", "residuals", "feature"]},
             "choices_by_task": PLOTS},
        ],
    },
    {
        "key": "joins",
        "title": "Add columns from other files (optional)",
        "intro": "Bring in information that lives in another file: holidays by date, prices by date, store details by "
                 "store number... Rows are matched on columns both files share. Every row of your table is kept.",
        "fields": [
            {"key": "data.joins", "type": "joins", "label": "Files to join", "default": [],
             "help": "Upload the other file here, pick the column(s) to match on, and choose what to do when it has "
                     "several rows for one match (e.g. two holidays on one day). For forecasts, number columns you "
                     "add can then be picked as 'Columns known in advance'. The same files are joined again when "
                     "you predict, so new data gets the same columns."},
        ],
    },
    {
        "key": "forecast",
        "tasks": ["forecast"],
        "title": "2. Forecast settings",
        "intro": "Several forecasting models race on past periods of your data (never the exam). Zero-shot models "
                 "(Chronos, TimesFM) were pre-trained on billions of time points and need no training on your data. "
                 "Needs the time-series extra: uv sync --extra timeseries.",
        "fields": [
            {"key": "forecast.time_column", "type": "column", "nullable": True, "label": "Date / time column",
             "help": "The column with the date or time of each row, e.g. 2024-03-01 or 2024-03-01 14:00."},
            {"key": "data.dayfirst", "type": "bool", "label": "Dates are written day first (31/12/2024)",
             "default": False, "advanced": True,
             "help": "Only matters for dates like 03/04/2024: ticked = 3 April, not ticked = 4 March (US order). "
                     "Dates in several formats in one column are read anyway; if more than 5% still can't be read, "
                     "the run stops and shows examples instead of quietly dropping rows."},
            {"key": "forecast.id_column", "type": "column_list", "default": [],
             "exclude": ["forecast.covariates", "forecast.time_column"], "label": "Series columns (optional)",
             "help": "If the file holds several series (one per shop, product, sensor), the column(s) that say which. "
                     "Tick two for one series per combination, e.g. store + product family. None = a single series."},
            {"key": "forecast.horizon", "type": "number", "label": "How far ahead", "default": 14,
             "min": 1, "max": 1000, "step": 1,
             "help": "Number of steps to forecast: 14 with daily data = two weeks. The last this-many steps of "
                     "each series are kept aside as the exam."},
            {"key": "forecast.freq", "type": "select", "label": "How often is there a value?", "default": None,
             "nullable": True,
             "help": "Detected automatically. Set it when the dates are irregular, or to forecast weekly totals "
                     "from daily rows.",
             "choices": [{"value": None, "label": "Detect automatically"}, {"value": "h", "label": "Every hour"},
                         {"value": "D", "label": "Every day"}, {"value": "B", "label": "Every working day"},
                         {"value": "W", "label": "Every week"}, {"value": "MS", "label": "Every month"},
                         {"value": "QS", "label": "Every quarter"}, {"value": "YS", "label": "Every year"}]},
            {"key": "forecast.models", "type": "multiselect", "label": "Models to race",
             "default": ["seasonal_naive", "ets", "lightgbm", "chronos_bolt_small"],
             "help": "Keep 'Repeat the last season' as a yardstick. Foundation models download once (Chronos-Bolt "
                     "small ~200 MB, TimesFM 3 ~1.3 GB) and then run offline. TimesFM 3 is for non-commercial "
                     "use only.",
             "choices": FORECAST_MODELS},
            {"key": "forecast.metric", "type": "select", "label": "Score that picks the winner", "default": "MASE",
             "choices": METRICS["forecast"],
             "help": "How the race is judged, on past periods of the training data."},
            {"key": "forecast.covariates", "type": "column_list", "label": "Columns known in advance", "default": [],
             "exclude": ["forecast.id_column", "forecast.time_column"],
             "help": "Only numeric columns can be used as values known in advance. "
                     "Examples include planned price, promotion 0/1, and holiday 0/1. "
                     "Used by TimesFM 3, Chronos-2, LightGBM and DeepAR. To forecast, you then add the future "
                     "rows with these filled in and the target empty."},
            {"key": "forecast.ensemble", "type": "bool", "label": "Allow a team of models", "default": True,
             "help": "A weighted mix of the best models; often a little better than the best single one."},
            {"key": "forecast.backtest_windows", "type": "number", "label": "Past periods to test on", "default": 2,
             "min": 1, "max": 10, "step": 1, "advanced": True,
             "help": "Each model forecasts this many past periods of the training data, and the average score "
                     "picks the winner. More = more reliable, slower, needs longer series."},
            {"key": "forecast.aggregate", "type": "select", "label": "Several rows for the same time", "default": "mean",
             "advanced": True,
             "help": "When two rows have the same series and time step (e.g. several sales on one day).",
             "choices": [{"value": "mean", "label": "Average them"}, {"value": "sum", "label": "Add them up"},
                         {"value": "last", "label": "Keep the last one"}]},
            {"key": "forecast.time_limit", "type": "number", "label": "Time limit (minutes)", "nullable": True,
             "default": None, "min": 1, "step": 1, "advanced": True,
             "help": "Empty = no limit. Models that don't fit in the time are skipped."},
        ],
    },
]

PRESETS = [
    {"key": "quick", "label": "Quick test (~30 sec)",
     "help": "Two fast models, no tuning. Check that everything works.",
     "values": {"compare.models": {"classification": ["lr", "dt"], "regression": ["lr", "dt"]},
                "compare.fold": 3, "tune.enabled": False, "ensemble.method": "none", "reports.plots": [],
                "forecast.models": {"forecast": ["seasonal_naive", "ets", "chronos_bolt_tiny"]},
                "forecast.backtest_windows": 1}},
    {"key": "balanced", "label": "Balanced (recommended)",
     "help": "Five strong models, light tuning. Good result in a few minutes.",
     "values": {"compare.models": {"classification": ["lr", "dt", "rf", "et", "lightgbm"],
                                   "regression": ["lr", "ridge", "lasso", "rf", "et", "lightgbm"]},
                "compare.fold": 5, "tune.enabled": True, "tune.n_iter": 20, "ensemble.method": "none",
                "forecast.models": {"forecast": ["seasonal_naive", "ets", "lightgbm", "chronos_bolt_small"]},
                "forecast.backtest_windows": 2}},
    {"key": "best", "label": "Best accuracy (slow)",
     "help": "More models, more tuning, and a stacked team of the top 3.",
     "values": {"compare.models": {"classification": ["lr", "rf", "et", "lightgbm", "gbc", "ada"],
                                   "regression": ["ridge", "huber", "rf", "et", "lightgbm", "gbr"]},
                "compare.fold": 5, "tune.enabled": True, "tune.n_iter": 50,
                "ensemble.method": "stack", "ensemble.top_n": 3,
                "forecast.models": {"forecast": ["seasonal_naive", "ets", "dynamic_theta", "lightgbm",
                                                 "direct_lightgbm", "tide", "patchtst", "chronos_bolt_base",
                                                 "chronos2_small", "toto2_small"]},
                "forecast.backtest_windows": 3}},
]

# One plain question that sets both the winner-picking score and the yes/no cut-off goal (UX-1).
# "binary" = two answers, "multiclass" = more, "regression" = a number. The first goal is the default.
GOALS = {
    "binary": [
        {"value": "balanced", "label": "Get both answers right, balanced",
         "help": "Missing a real case and a false alarm are about equally bad.",
         "sets": {"compare.sort_metric": "F1", "threshold.metric": "auto"}},
        {"value": "catch", "label": "Catch as many real cases as possible",
         "help": "Missing one is worse than a false alarm (fraud, disease, machine failure). Models are compared "
                 "on how well they rank cases (AUC), then the cut-off is set to favour catching them (F2).",
         "sets": {"compare.sort_metric": "AUC", "threshold.metric": "F2"}},
        {"value": "precise", "label": "Avoid false alarms",
         "help": "Wrongly flagging is worse (blocking good customers, costly follow-ups). Models are compared on "
                 "ranking (AUC), then the cut-off is set so that flags are rarely wrong (F0.5).",
         "sets": {"compare.sort_metric": "AUC", "threshold.metric": "F0.5"}},
        {"value": "accuracy", "label": "Just be right as often as possible",
         "help": "Only when both answers are common. With a rare answer, this can pick a model that never predicts it.",
         "sets": {"compare.sort_metric": "Accuracy", "threshold.metric": "Accuracy"}},
    ],
    "multiclass": [
        {"value": "balanced", "label": "Do well on every answer, also the rare ones",
         "help": "Each answer counts the same, whatever its size (Macro F1).",
         "sets": {"compare.sort_metric": "Macro F1"}},
        {"value": "accuracy", "label": "Just be right as often as possible",
         "help": "Common answers count most (Accuracy).", "sets": {"compare.sort_metric": "Accuracy"}},
    ],
    "regression": [
        {"value": "typical", "label": "Small mistakes on average",
         "help": "Off by ₹2,000 on average is what you care about (MAE). Robust to a few odd rows.",
         "sets": {"compare.sort_metric": "MAE"}},
        {"value": "no_big_misses", "label": "Avoid big misses",
         "help": "One miss of ₹50,000 is much worse than ten of ₹5,000 (RMSE).",
         "sets": {"compare.sort_metric": "RMSE"}},
        {"value": "percent", "label": "Small mistakes in percent",
         "help": "Being 10% off matters, whether the value is big or small (MAPE). Not for values near 0.",
         "sets": {"compare.sort_metric": "MAPE"}},
    ],
}

RESULT_HELP = {
    "test_scores": "Scores on the locked-away exam data the model never saw. These are the honest numbers to report.",
    "cv_scores": "Average score during training (cross-validation). Used to pick the winner; usually a bit higher than the exam.",
    "leaderboard": "Every model that competed, best first. 'Time (s)' is training time - a fast model with nearly the same score can be the smarter pick.",
    "baseline": "Compare with the 'Dummy' model: if your winner isn't clearly better, the data may not contain a usable signal.",
    "confidence_range": "The range under each score is a 95% confidence range: with a different set of exam rows "
                        "the score would likely land anywhere in it. Two runs whose ranges overlap a lot may "
                        "not really differ.",
    "threshold": "The yes/no cut-off was chosen on the training data with cross-validation, so the exam score "
                 "is still honest. On small data the best cut-off is uncertain; check the comparison below.",
    "fairness": "The exam rows, split by group. Different selection rates can be fair when the real rates differ "
                "(compare with 'actually'), but a lower catch rate means one group's real cases are missed more "
                "often. Small groups are too noisy to judge. Whether a gap is acceptable is a human decision.",
    "exam_lock": "The exam score is hidden so you choose between runs by their training (CV) score. Looking at the "
                 "exam for every run and keeping the best quietly turns the exam into training data, and the "
                 "score you report becomes too optimistic. Reveal it once, for the run you choose.",
    "exam_views": "The exam rows of this file have now been looked at in {n} runs. The more runs you choose between "
                  "by their exam score, the more optimistic the best one is.",
    "reasons": "Each reason shows a column's value and how much it moved this prediction compared with typical "
               "values from the training data (in percentage points of the chance, or in the target's unit). "
               "It looks at one column at a time, so it is a guide, not proof.",
    "reasons_approx": "These reasons are approximate: each column is swapped for typical training values one at a "
                      "time, so effects of two columns together are split or missed, and related columns can share "
                      "credit. Install the SHAP extra (uv sync --extra shap) for exact values on tree models.",
    "reasons_exact": "These reasons are exact SHAP values for this tree model: each column's share of the move away "
                     "from the typical prediction. They still describe the model, not cause and effect in the world.",
    "leak_limits": "A column can leak even if it is not flagged: the check scores one column at a time, so it misses "
                   "answers given away by two columns together (like total and paid) and leaks just under the "
                   "warning level. Ask for each column: would I know it before the outcome?",
    "data_report": "Things worth knowing before training. None of them stops you; each says what to check.",
    "drift": "Values far from what the model saw in training. It still predicts, but for those rows "
             "it is guessing outside its experience. Check units, typos and whether the data source changed.",
    "tuning": "When several models are fine-tuned, the best one after tuning wins, even if it was not first before.",
    "leakage_preview": "This quick check looked at every row of the file, including the rows kept aside for the final "
                       "exam, so it is only a preview. The real check runs again on the training rows only when "
                       "training starts; 'Remove columns that leak' lets that check decide.",
    "leakage": "These columns predict the answer almost perfectly on their own. That usually means they are "
               "recorded after the outcome. If so, ignore them and train again.",
    "classification_metrics": {
        "accuracy": "Share of exam rows predicted correctly.",
        "precision": "Of the rows flagged as the positive class, how many really were.",
        "recall": "Of the real positive rows, how many were caught.",
        "f1": "Balance of precision and recall (positive class).",
        "auc": "Ranking quality: 0.5 = coin flip, 1.0 = perfect.",
    },
    "regression_metrics": {
        "mae": "Average mistake, in the target's own unit.",
        "rmse": "Typical mistake, with big misses counted more.",
        "r2": "Share of variation explained (1 = perfect, 0 = no better than the average).",
        "mape": "Average mistake as a share of the true value (0.10 = 10%).",
    },
}





# =====================================================================
# Per-model settings (compare.model_params)
# Each entry: what the setting does, and what happens when you raise / lower it.
# The names are the real names the model library uses, so the same names work in params.yaml.
# Leave a setting empty in the UI = the model's built-in default is used.
# =====================================================================
def _p(name, label, type_, default, help_, more=None, less=None, **kw):
    d = {"name": name, "label": label, "type": type_, "default": default, "help": help_}
    if more:
        d["more"] = more
    if less:
        d["less"] = less
    d.update(kw)
    return d


N_TREES = _p("n_estimators", "Number of trees", "int", 100,
             "How many trees are built and combined.",
             more="Steadier, slightly better results; training and prediction get slower. Gains usually stop after a few hundred.",
             less="Faster, but results jump around more.", min=10, max=3000, step=10)
MAX_DEPTH = _p("max_depth", "Max tree depth", "int", None,
               "How many questions deep each tree may go. Empty = no limit.",
               more="Learns finer detail, but may memorise the training data (overfit).",
               less="Simpler rules that generalise better, but may miss real patterns.", min=1, max=100, step=1)
MIN_LEAF = _p("min_samples_leaf", "Min rows per leaf", "int", 1,
              "Each final answer (leaf) must be backed by at least this many training rows.",
              more="Smoother, less overfitting - good for noisy data.",
              less="Can react to very small groups, including noise.", min=1, max=500, step=1)
MIN_SPLIT = _p("min_samples_split", "Min rows to split", "int", 2,
               "A group of rows is only split further if it has at least this many rows.",
               more="Fewer, broader rules.", less="More, finer rules.", min=2, max=500, step=1)
MAX_FEAT = _p("max_features", "Columns tried per split", "select", None,
              "How many columns each split may look at. Fewer = more variety between trees.",
              choices=[{"value": "sqrt", "label": "√ of all columns (common for classification)"},
                       {"value": "log2", "label": "log₂ of all columns (even fewer)"},
                       {"value": 1.0, "label": "All columns"},
                       {"value": 0.5, "label": "Half of the columns"}],
              more="Each tree is stronger but trees are more alike.",
              less="Trees differ more; often better as a team, and faster.")
CLASS_W = _p("class_weight", "Give rare classes more weight", "select", None,
             "Makes mistakes on the rare class count more. A cheap alternative to 'Balance rare classes'.",
             choices=[{"value": None, "label": "No (equal weight)"},
                      {"value": "balanced", "label": "Balanced (rare class counts more)"}],
             more="'Balanced' catches more of the rare class (higher recall) but raises more false alarms.")
CRIT_C = _p("criterion", "Split quality measure", "select", "gini",
            "How a split is judged. Results are usually very similar.",
            choices=[{"value": "gini", "label": "Gini (default, fast)"},
                     {"value": "entropy", "label": "Entropy"},
                     {"value": "log_loss", "label": "Log loss"}])
CRIT_R = _p("criterion", "Split quality measure", "select", "squared_error",
            "How a split is judged.",
            choices=[{"value": "squared_error", "label": "Squared error (default)"},
                     {"value": "absolute_error", "label": "Absolute error (less affected by extremes, slower)"},
                     {"value": "friedman_mse", "label": "Friedman MSE"}])
LR_RATE = _p("learning_rate", "Learning rate", "float", 0.1,
             "How big a correction each new tree makes.",
             more="Learns faster with fewer trees, but can overshoot and overfit.",
             less="More careful learning; usually better, but needs MORE trees (raise 'Number of trees' too).",
             min=0.001, max=1, step=0.01)
SUBSAMPLE = _p("subsample", "Share of rows per tree", "float", 1.0,
               "Each tree learns from a random share of the rows.",
               more="Uses more data per tree.", less="Adds variety and fights overfitting (0.7-0.9 is common).",
               min=0.1, max=1, step=0.05)
ALPHA_REG = lambda default, what: _p(  # noqa: E731
    "alpha", "Regularisation strength", "float", default,
    f"How strongly the model is held back from extreme {what}.",
    more="Simpler, more cautious model - less overfitting, may underfit.",
    less="Follows the data more closely - may overfit.", min=0.0, max=1000, step=0.1)

LGBM = [
    N_TREES,
    LR_RATE,
    _p("num_leaves", "Leaves per tree", "int", 31,
       "The main complexity knob for LightGBM: how many final answers each tree can have.",
       more="Captures more complex patterns; overfits faster on small data.",
       less="Simpler trees; safer for small datasets.", min=2, max=1024, step=1),
    _p("max_depth", "Max tree depth", "int", -1,
       "Limits how deep trees grow. -1 = no limit (num_leaves controls size instead).",
       more="More detail.", less="Simpler trees, less overfitting.", min=-1, max=64, step=1),
    _p("min_child_samples", "Min rows per leaf", "int", 20,
       "Each leaf must be backed by at least this many rows.",
       more="Smoother model, less overfitting.", less="Can learn from tiny groups (and noise).", min=1, max=1000, step=1),
    _p("feature_fraction", "Share of columns per tree", "float", 1.0,
       "Each tree only sees a random share of the columns.",
       more="Each tree uses all information.", less="More variety, less overfitting, faster.", min=0.1, max=1, step=0.05),
    _p("bagging_fraction", "Share of rows per tree", "float", 1.0,
       "Each tree learns from a random share of the rows. Only works if 'Row sampling every N trees' is above 0.",
       less="More variety, less overfitting, faster.", min=0.1, max=1, step=0.05),
    _p("bagging_freq", "Row sampling every N trees", "int", 0,
       "How often a new random share of rows is drawn. 0 = off (then 'Share of rows' has no effect).",
       min=0, max=20, step=1),
    _p("reg_alpha", "L1 regularisation", "float", 0.0,
       "Pushes unimportant details to zero.", more="Simpler model.", less="More freedom.", min=0, max=100, step=0.1),
    _p("reg_lambda", "L2 regularisation", "float", 0.0,
       "Keeps tree outputs small and calm.", more="Smoother model.", less="More freedom.", min=0, max=100, step=0.1),
]
KNN = [
    _p("n_neighbors", "Number of neighbours (K)", "int", 5,
       "How many most-similar past rows are consulted.",
       more="Smoother, more stable answers; may blur real differences.",
       less="Reacts to very local patterns, including noise.", min=1, max=200, step=1),
    _p("weights", "Neighbour weighting", "select", "uniform", "Should closer neighbours count more?",
       choices=[{"value": "uniform", "label": "Equal votes"},
                {"value": "distance", "label": "Closer neighbours count more"}]),
    _p("metric", "Distance measure", "select", "minkowski", "How 'similar' is measured.",
       choices=[{"value": "minkowski", "label": "Straight-line (default)"},
                {"value": "manhattan", "label": "City-block (sum of differences)"}]),
]

_MP_CLS = {
    "lr": [
        _p("C", "Model freedom (C)", "float", 1.0,
           "Opposite of regularisation: how freely the model fits the data.",
           more="Fits the training data more closely - may overfit.",
           less="More cautious, simpler model - may underfit.", min=0.0001, max=1000, step=0.1),
        CLASS_W,
        _p("max_iter", "Max training steps", "int", 1000,
           "Raise it only if the log warns that training 'did not converge'.", min=100, max=20000, step=100),
    ],
    "dt": [MAX_DEPTH, MIN_LEAF, MIN_SPLIT, CRIT_C, CLASS_W],
    "rf": [N_TREES, MAX_DEPTH, MIN_LEAF, MAX_FEAT, CLASS_W, CRIT_C],
    "et": [N_TREES, MAX_DEPTH, MIN_LEAF, MAX_FEAT, CLASS_W],
    "lightgbm": LGBM + [CLASS_W],
    "gbc": [N_TREES, LR_RATE, {**MAX_DEPTH, "default": 3}, SUBSAMPLE, MIN_LEAF],
    "ada": [{**N_TREES, "default": 50}, {**LR_RATE, "default": 1.0}],
    "knn": KNN,
    "nb": [_p("var_smoothing", "Smoothing", "float", 1e-9,
              "Adds a tiny bit of stability. Rarely needs changing.", min=0, max=1, step=0.000001)],
    "svm": [ALPHA_REG(0.0001, "weights"),
            _p("penalty", "Penalty type", "select", "l2", "How the model is held back.",
               choices=[{"value": "l2", "label": "L2 (default)"}, {"value": "l1", "label": "L1 (drops useless columns)"},
                        {"value": "elasticnet", "label": "Mix of both"}])],
    "rbfsvm": [_p("C", "Model freedom (C)", "float", 1.0, "How freely the boundary bends to fit the data.",
                  more="Fits tighter - may overfit.", less="Smoother boundary.", min=0.001, max=1000, step=0.1),
               CLASS_W],
    "ridge": [ALPHA_REG(1.0, "weights"), CLASS_W],
    "lda": [_p("solver", "Solver", "select", "svd", "Calculation method. Rarely matters.",
               choices=[{"value": "svd", "label": "SVD (default)"}, {"value": "lsqr", "label": "Least squares"}])],
    "qda": [_p("reg_param", "Regularisation", "float", 0.0, "Stabilises the model on small data.",
               more="More stable, simpler.", min=0, max=1, step=0.05)],
    "mlp": [ALPHA_REG(0.0001, "weights"),
            _p("max_iter", "Max training rounds", "int", 500, "Raise if the log warns about convergence.",
               min=50, max=5000, step=50)],
    "dummy": [_p("strategy", "Guessing rule", "select", "prior", "How the dummy guesses.",
                 choices=[{"value": "prior", "label": "Most common class (default)"},
                          {"value": "stratified", "label": "Random, following class shares"},
                          {"value": "uniform", "label": "Completely random"}])],
}
_MP_REG = {
    "lr": [_p("fit_intercept", "Use a starting value (intercept)", "select", True,
              "Almost always keep this on.", choices=[{"value": True, "label": "Yes"}, {"value": False, "label": "No"}])],
    "ridge": [ALPHA_REG(1.0, "weights")],
    "lasso": [ALPHA_REG(1.0, "weights (and drops weak columns entirely)")],
    "en": [ALPHA_REG(1.0, "weights"),
           _p("l1_ratio", "Lasso vs Ridge mix", "float", 0.5, "0 = pure Ridge, 1 = pure Lasso.",
              more="Drops more columns completely.", less="Keeps all columns, shrinks them.", min=0, max=1, step=0.05)],
    "huber": [_p("epsilon", "Outlier tolerance", "float", 1.35,
                 "Errors bigger than this are treated as outliers and count less.",
                 more="Behaves more like normal linear regression.",
                 less="Ignores extreme values more strongly.", min=1.0, max=5, step=0.05),
              ALPHA_REG(0.0001, "weights")],
    "br": [],
    "dt": [MAX_DEPTH, MIN_LEAF, MIN_SPLIT, CRIT_R],
    "rf": [N_TREES, MAX_DEPTH, MIN_LEAF, MAX_FEAT, CRIT_R],
    "et": [N_TREES, MAX_DEPTH, MIN_LEAF, MAX_FEAT],
    "lightgbm": LGBM,
    "gbr": [N_TREES, LR_RATE, {**MAX_DEPTH, "default": 3}, SUBSAMPLE, MIN_LEAF],
    "ada": [{**N_TREES, "default": 50}, {**LR_RATE, "default": 1.0}],
    "knn": KNN,
    "svm": [_p("C", "Model freedom (C)", "float", 1.0, "How closely the model follows the data.",
               more="Follows the data more closely - may overfit.", less="Smoother.", min=0.001, max=1000, step=0.1),
            _p("epsilon", "Ignore errors smaller than", "float", 0.1,
               "Mistakes smaller than this are not penalised at all.", more="Rougher, simpler fit.",
               less="Tries to be exact everywhere.", min=0, max=100, step=0.05)],
    "mlp": [ALPHA_REG(0.0001, "weights"),
            _p("max_iter", "Max training rounds", "int", 500, "Raise if the log warns about convergence.",
               min=50, max=5000, step=50)],
    "dummy": [_p("strategy", "Guessing rule", "select", "mean", "How the dummy guesses.",
                 choices=[{"value": "mean", "label": "Always the average"}, {"value": "median", "label": "Always the median"}])],
}
MODEL_PARAMS = {"classification": _MP_CLS, "regression": _MP_REG}
MODEL_PARAMS_HELP = {
    "intro": "Off = every model uses sensible built-in settings (best place to start). "
             "On = you can fix individual settings per model. Leave a box empty to keep the built-in default.",
    "tuning": "Settings you fix here stay fixed during fine-tuning; tuning only searches the remaining settings.",
    "where": "Your settings are used while comparing, tuning, combining and for the final model. "
             "The model race shows '(custom)' next to models with your settings.",
}


def _with_params_defaults(sections: list) -> list:
    """Field defaults come from params.yaml (the one source of defaults, VAL-3), so the UI, the CLI and the API
    start from the same values; the "default" written above is only used for keys params.yaml doesn't have."""
    import copy

    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    import settings
    params = yaml.safe_load(settings.load()["params_file"].read_text()) or {}
    out = copy.deepcopy(sections)
    for f in (f for sec in out for f in sec["fields"] if "default" in f):
        d = params
        for k in f["key"].split("."):
            d = d.get(k, KeyError) if isinstance(d, dict) else KeyError
        if d is not KeyError:
            f["default"] = d if d is not None or f["type"] != "column_list" else []
    return out


def all_options() -> dict:
    return {"task_guide": TASK_GUIDE, "sections": _with_params_defaults(SECTIONS), "presets": PRESETS,
            "result_help": RESULT_HELP,
            "goals": GOALS,
            "model_params": MODEL_PARAMS, "model_params_help": MODEL_PARAMS_HELP}
