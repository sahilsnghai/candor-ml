# Help: learn and use Candor

This guide is for beginners. It uses short sentences and simple words. You do not need to know machine learning. Read it from the top, or jump to a part:

1. [What is this tool?](#1-what-is-this-tool)
2. [Words you need to know](#2-words-you-need-to-know)
3. [How to use it (step by step)](#3-how-to-use-it-step-by-step)
4. [Which problem type do I have?](#4-which-problem-type-do-i-have)
5. [Every option, explained](#5-every-option-explained)
6. [Every model, explained](#6-every-model-explained)
7. [Scores: how to judge a model](#7-scores-how-to-judge-a-model)
8. [Reading the results page](#8-reading-the-results-page)
9. [How to make a model better (tuning guide)](#9-how-to-make-a-model-better-tuning-guide)
10. [Using your model after training](#10-using-your-model-after-training)
11. [19 examples: what to choose and why](#11-19-examples-what-to-choose-and-why)
12. [Kaggle datasets to practise with](#12-kaggle-datasets-to-practise-with)
13. [Problems and fixes](#13-problems-and-fixes)

---

## 1. What is this tool?

You have a **table** (a CSV file, like an Excel sheet). Each **row** is one example from the past: one customer, one house, one day of sales. One **column** has the answer you want to predict in the future. For example: "did this customer leave?", "what was the price?", "how much did we sell?".

The tool does this for you:

1. It reads your table and **cleans** it (fills empty cells, removes copies).
2. It **hides some rows** as a final exam. The models never see these rows while learning.
3. It **trains many models** (different ways of learning) and lets them compete.
4. It **picks the winner**, and can make the winner a little better (tuning).
5. It gives the winner the **final exam** and tells you, in plain words, how good it is.
6. You can then **use the model** on new rows, see **why** it predicted something, and watch how it does in **real life**.

Everything runs on your own computer. Your data is never sent to the internet.

**What is downloaded, and when.** Only the pretrained forecasting models (Chronos, Toto, TimesFM) need the internet, to download their "brain" (the model weights) from huggingface.co the first time you use one: Chronos-Bolt small is about 200 MB, TimesFM 3 about 1.3 GB. Nothing is uploaded. After that, a run that only uses downloaded models makes no network calls at all. To download ahead of time (for example before going offline), run `python scripts/download_models.py` (the models in `params.yaml`), or name them: `python scripts/download_models.py timesfm3`. The weights are saved in `model_cache_dir` from `configuration.json` (default: Hugging Face's own folder). Classification, regression and the other forecasting models never use the internet.

**What it is not:** it does not collect or join data for you. It needs **one clean table** with the answer column. Deciding *what* to predict (for example, "a customer has left if they did not buy for 90 days") is your job. This part is often the hardest and most important.

---

## 2. Words you need to know

Read this once. Every later part uses these words.

| Word | Simple meaning | Example |
|---|---|---|
| **Row** | One example | One customer |
| **Column** | One piece of information about each example | Age, city, price |
| **Target** (or label) | The column you want to predict | `churn` (yes/no), `price` |
| **Feature** | A column the model uses to predict the target | Age, tenure, contract |
| **Model** | A method that learns a rule from past rows | "Customers on monthly contracts with short tenure often leave" |
| **Training** | The model looks at past rows and learns | |
| **Prediction** | The model's answer for a row | "yes, 84% sure" |
| **Test set** (the exam) | Rows hidden from the model during training, used once at the end | 20% of rows |
| **Cross-validation (CV)** | A fair practice test during training: the training rows are cut into 5 parts; the model learns on 4 and is tested on 1, five times | Used to pick the winner |
| **Overfitting** | The model memorises the training rows but fails on new rows. Like a student who memorises answers but does not understand | Very high CV score, low exam score |
| **Underfitting** | The model is too simple and misses the pattern | Low scores everywhere |
| **Leakage** | A column that "gives away" the answer, because it is only known *after* the answer. The score looks amazing, but the model is useless in real life | `refund_amount` when predicting fraud |
| **Classification** | Predict a category | yes/no, A/B/C |
| **Regression** | Predict a number | price, days, kilograms |
| **Forecasting** | Predict future values of something measured over time | sales for the next 14 days |
| **Probability / confidence** | How sure the model is, from 0 to 1 | 0.84 = 84% sure |
| **Cut-off** (threshold) | For yes/no: above this chance, the answer is "yes" | 0.5 normally; 0.3 means "yes" from 30% |
| **Metric** (score) | A number that says how good the predictions are | Accuracy, F1, MAE |
| **Baseline** | A very simple guess to compare with | "Always say no", "repeat last week" |
| **Hyperparameter** | A setting of a model, chosen before training | Number of trees, tree depth |
| **Tuning** | Trying many hyperparameter settings to find better ones | 20 tries |
| **Ensemble** (team-up) | Combining several models; often a bit better than one | Average of 3 models |
| **Imbalance** | One answer is rare | 1 fraud in 600 payments |
| **Drift** | New data looks different from the training data | Prices now in dollars, not rupees |
| **Horizon** | In forecasting: how many steps ahead | 16 days |
| **Covariate** | In forecasting: an extra column that helps, known for the future too | Planned promotion, holiday |
| **Backtest** | In forecasting: pretend it is an earlier date, forecast, and check against what really happened | |
| **Zero-shot / foundation model** | A big model trained beforehand on huge amounts of data. It can forecast your data without training on it | TimesFM 3, Chronos |

**The one rule to remember:** the exam (test set) is used **only once, at the end**. Nothing is chosen using it. If you choose things using the exam, the exam score becomes too optimistic. This tool is built to protect that rule.

---

## 3. How to use it (step by step)

### 3.1 Start

On a Mac, first run `brew install libomp` once (a library LightGBM needs; get Homebrew from https://brew.sh). On a minimal Linux (a server or a slim container), run `sudo apt install libgomp1` once for the same reason.

```bash
git clone https://github.com/sahilsnghai/candor-ml.git && cd candor-ml   # get the code (once)
uv sync                                   # install (once)
uv sync --extra timeseries                # only if you want forecasting (big download, ~1 GB)
uv run python -m app.serve
```

Open **http://localhost:8000** in your browser. Only this computer can open it. To share it with colleagues, switch login on first ([reference](REFERENCE.md#148-server-settings-users-and-security) section 14.8): without login the server refuses other computers, because everyone would be an admin.

### 3.2 The new-run page (step by step mode)

The page opens in **Step by step** mode. You can switch to **All options** at the top at any time. Nothing you chose is lost.

**No data yet?** Under the box, **Try it with sample data** has three small made-up tables: customer churn (yes/no), house prices (a number) and daily shop sales (a forecast, only when forecasting is installed). One click loads it, fills in the column to predict and the 30-second "Quick test" settings, and opens the last step: press **Start training**.

**Your data.** Drop a CSV or Excel (.xlsx) file in the box. Excel uploads use the first sheet by default, and the API accepts a `sheet` query parameter with a worksheet name to select another sheet. Older `.xls` files must be saved as `.xlsx` or CSV first. The upload size limit applies to the original file, and compressed Excel contents are also checked before reading. Rules for the file:
- The first row is the header (column names).
- One row per example.
- One column with the answer.
- Commas between values (for CSV files).

You see the number of rows and columns, and a table of every column. Columns that look like IDs are marked and ignored automatically: columns named like an ID (customer_id, phone, email) and text codes that differ in every row. A whole-number column is never treated as an ID just because every value is different (it could be a size or a price); untick or tick any column yourself.

**Step 1: What to predict.**
- Pick the **column to predict**. The tool guesses from names like churn, price, sales.
- Pick the **problem type**: Classification, Regression or Forecast (see [part 4](#4-which-problem-type-do-i-have)).
- **Columns to ignore**: click a column to cross it out. Ignore IDs, names, phone numbers, and anything known only *after* the answer.
- Read the **data report**: copies, empty columns, extreme values. Each line says what to check.
- If you see **"Possible leak"**, a column predicts the answer almost perfectly. Usually it is known only after the answer. Click **Ignore these columns** if that is true.
- Answer **"What matters most?"** in plain words. This sets the score that picks the winner (and, for yes/no, the cut-off).

**Step 2: How long can you wait?**
- **Quick test** (~30 seconds): 2 fast models, no tuning. Use it to check that everything works.
- **Balanced** (a few minutes): 5 strong models, light tuning. Good default.
- **Best accuracy** (slow): more models, more tuning, a team of the top 3.

**Step 3: Important checks.** A few questions that decide whether your score is honest:
- **How to pick the exam rows**: random, per group, or by time (see [5.2](#52-data-split-the-exam)).
- **Fairness columns**: for example gender or age; the results then show scores per group.
- **Quick look**: train on a sample first if the file is big.

**Step 4: Review and start.** The right-hand panel shows a summary. Press **▶ Start training**.

The right-hand panel also has:
- Live error checking: you cannot start with invalid settings.
- The settings as **YAML** (you can paste it into `params.yaml`), **JSON**, or an **API call**.
- **Import a params.yaml**: paste settings to fill the form.
- **Hide the exam score until I pick my final run**: tick it when you plan to try many versions (see [5.11](#511-hide-the-exam-score-exam-lock)).

### 3.3 While it trains

The run page shows a progress bar, the steps, a **live model race** table that grows as each model finishes, and the technical log. You can close the page and come back. **Stop** ends the run.

### 3.4 When it is finished

You get the results page (see [part 8](#8-reading-the-results-page)). From there you can:
- **Use the model on new data** (upload a CSV, get predictions, optionally with reasons).
- **Download the model** as a .zip (with instructions inside).
- **↻ Run again with changes**, **⟲ Reproduce** (same run again, same scores), **⭐ Put in use** (stable name for apps).

### 3.5 Without the browser (command line + YAML)

Everything in the UI is also a setting in `params.yaml`. Edit it, then run the three steps:

```bash
dvc repro                       # if DVC is set up in the folder
# or, without DVC:
python src/ingest.py && python src/train.py && python src/evaluate.py
python src/predict.py --input new_rows.csv --output predictions.csv --explain
```

Ready files are in `examples/`. Copy one over `params.yaml` to start.

### 3.6 Compare runs, Models in use

- **Compare runs** (top bar): pick 2 or more finished runs; see scores side by side and every setting that is different. Choose by the **CV score**, not the exam score.
- **Models in use** (top bar): models with a stable name that apps call. Shows real-life quality over time.

---

## 4. Which problem type do I have?

Ask: **what does the answer column look like?**

| The answer is... | Type | Examples |
|---|---|---|
| One of a few words or codes | **Classification** | yes/no, spam/not spam, basic/pro/enterprise, 0/1 |
| A number where "close" is good | **Regression** | price 52.3 lakh, 3.6 days, 1,240 units |
| A number measured again and again over time, and you want the *next* values | **Forecast** | daily sales per shop, hourly electricity use |

**Tricky cases:**
- Numbers that are really categories (1 = basic, 2 = pro, 3 = enterprise): **classification**.
- Star ratings 1–5: usually classification. Use regression if "4 instead of 5" is a smaller mistake than "1 instead of 5".
- "How many units will *this customer* buy?" with one row per customer: **regression**. "How many units will *the shop* sell next week?" from a history of weeks: **forecast**.
- Two answers (yes/no) is called **binary** classification. More than two is **multi-class**.

---

## 5. Every option, explained

For each option: what it does, the default, and when to change it. If you are not sure, **keep the default**. The defaults are safe.

### 5.1 What to predict

| Option | What it means | Advice |
|---|---|---|
| Column to predict (`data.target`) | The answer column | Must be in every training row. Rows with an empty answer are removed. |
| Problem type (`base.task`) | classification / regression / forecast | See part 4 |
| Columns to ignore (`data.drop_columns`) | Columns the model will not use | Always ignore IDs, names, phone numbers, emails, and anything known only after the answer. Why IDs? A model can memorise "customer 1043 left", which never helps for new customers. |

### 5.2 Data split (the exam)

| Option | Default | What it means and when to change |
|---|---|---|
| Test set size (`data.test_size`) | 20% | Share of rows hidden for the exam. Small data (under 1,000 rows): 25%. Very big data: 10% is enough. |
| Keep class balance (`data.stratify`) | on | The exam gets the same mix of answers as the training rows. Keep it on, especially with rare answers. |
| Remove duplicate rows (`data.drop_duplicates`) | on | Exact copies could land in training **and** exam, which makes the exam too easy. Turn off only if copies are real separate events. |
| How to pick the exam rows (`data.split`) | random | **random**: each row is an independent case (one row per customer). **group**: the file has several rows for the same customer / patient / shop; all rows of one group go to training **or** exam, never both. **time**: rows happen over time; the oldest rows train and the newest rows are the exam, exactly like real use. Rows of the same date always stay together. |
| Group column (`data.group_column`) | – | Needed for `group`, for example `customer_id`. Used only to split, not as an input. |
| Date / time column (`data.time_column`) | – | Needed for `time`. Used only to order rows, not as an input. |
| Dates are written day first (`data.dayfirst`) | off | For dates like 03/04/2024: on = 3 April, off = 4 March. Several formats in one column are read anyway; if more than 5% of the dates can't be read, the run stops and shows examples. |
| Check for answer-revealing columns (`data.leakage_check`) | warn | Tests every column alone. A column that alone predicts the answer almost perfectly is suspicious. `warn` shows it; `drop` removes it; `off` skips the check. |
| Suspicion level (`data.leakage_threshold`) | 0.98 | A column is flagged when its score alone reaches this. Honest strong columns rarely pass 0.95; real leaks usually score 0.99+. |
| Columns with sentences (`data.free_text`) | drop | Columns like "complaint text". `drop` removes them; `use` turns words into numbers (TF-IDF: how often each word appears); `keep` treats each sentence as a category (rarely useful). |
| Check fairness for these columns (`data.sensitive_columns`) | none | After training, exam scores are shown per group (for example men / women). Works even if the column is ignored as an input. |
| Quick look: use only this many rows (`data.sample_rows`) | all rows | For big files (100,000+ rows): try 20,000 first to get a fast, rough answer. |
| Random seed (`base.random_state`) | 42 | Any number. The same number gives the same result every time. |

**Why "group" and "time" matter (example).** A shop has 5 rows per customer. With a random split, rows of the same customer are in training and in the exam. The model "recognises" the customer and the exam is too easy. Real new customers will get worse predictions than the exam promised. Group split fixes this.

### 5.3 Data cleaning (preprocessing)

The model can only learn from numbers, with no empty cells. Cleaning prepares the data. It is learned on the training rows only and saved inside the model, so new data is cleaned the same way.

| Option | Default | Simple explanation | When to change |
|---|---|---|---|
| Fill empty numbers with (`numeric_imputation`) | median | The middle value of the column | `mean` (average) is fine when there are no extreme values; `zero` if empty really means 0 |
| Fill empty categories with (`categorical_imputation`) | mode | The most common value | Use a text like `"missing"` if being empty means something (e.g. "no payment method set") |
| Smart filling (`imputation_type: iterative`) | simple | Predicts each empty cell from the other columns | Many related columns with gaps. Slower. |
| Scale numbers (`normalize`) | on | Puts all numbers on a similar scale. Important for linear models, KNN, SVM, neural networks. Trees do not care. | Keep on |
| Scaling method (`normalize_method`) | zscore | zscore = "how far from average"; minmax = 0 to 1; robust = ignores extreme values | `robust` if there are many extreme values |
| Balance rare classes (`fix_imbalance`) | off | Creates extra examples of the rare answer (SMOTE) or removes common ones | Rare answer (under 10%) **and** you care about catching it. Often the yes/no cut-off (5.8) is simpler and better. Slow on big data. |
| Make numbers less skewed (`transformation`) | off | Reshapes columns with long tails (income) | Linear models with very skewed columns |
| Reshape the target (`transform_target`, regression) | off | Works on a reshaped target (like a log), then converts back | Target with a long tail: house prices, salaries |
| Remove outliers (`remove_outliers`) | off | Removes the strangest 5% of training rows | Only if strange rows are errors, not real cases |
| One-hot limit (`max_encoding_ohe`) | 25 | Categories with ≤ 25 values become yes/no columns; more values use "target encoding" (the average answer for that category) | Rarely |
| Remove near-duplicate columns (`remove_multicollinearity`) | off | Drops one of two columns that move together (height in cm and in inches) | Linear models; many similar columns |
| Polynomial features | off | Adds products of columns (a×b) to find curved patterns | Small data with linear models. Can't be used together with feature selection or outlier removal (a known bug in the library). |
| Feature selection (`feature_selection`) | off | Keeps only the most useful columns | Very many columns (100+) |
| PCA (`pca`) | off | Squeezes many columns into fewer "summary" columns | Very many numeric columns; makes the model harder to explain |
| Extra settings (JSON) | – | Any other PyCaret `setup()` option, for experts | |

### 5.4 Models and score

| Option | Default | Meaning |
|---|---|---|
| Score that picks the winner (`compare.sort_metric`) | F1 / MAE | The most important choice. See [part 7](#7-scores-how-to-judge-a-model). The "What matters most?" question sets it for you. |
| Models to try (`compare.models`) | 5 strong models | Each ticked model is trained and scored. More models = longer wait. None ticked = all models (slow). |
| Fixed settings per model (`compare.model_params`) | none | Give a model your own settings, e.g. 500 trees. Tuning will not change them. |
| Practice rounds (`compare.fold`) | 5 | Cross-validation parts. 5 is normal. 3 is faster for big data; 10 is steadier for small data. |
| Time budget (`compare.budget_time`) | none | Stop trying new models after this many minutes |

### 5.5 Fine-tuning

| Option | Default | Meaning |
|---|---|---|
| Fine-tune the winner (`tune.enabled`) | on | Tries other settings for the winner. If tuning makes it worse, the original is kept. |
| Number of tries (`tune.n_iter`) | 20 | Settings combinations per model. 20 is balanced; 50+ for a final model. |
| How many top models to fine-tune (`tune.top_n`) | 1 | When the top models are close, the runner-up can win after tuning. 2–3 is worth it. |
| Time limit (`tune.time_limit`) | none | Minutes for all tuning. Fewer tries are done if needed. |
| Search engine (`tune.search_library`) | scikit-learn | `optuna` learns from earlier tries (smarter). Needs `uv add optuna`. |
| Custom search space (`tune.custom_grid`) | none | For experts, with ONE model selected: the exact values to try |

### 5.6 Team-up (ensemble)

| Method | Simple meaning | When |
|---|---|---|
| none | Use the single best model | Default; easiest to explain |
| blend | The top N models vote (or average) | Often +1–2%; for a final model |
| stack | A small model learns how to combine the top N | Often best; slower; harder to explain |
| bagging | Many copies of the winner, each on a random part of the data | Unstable models (decision tree) |
| boosting | Copies that each fix the last one's mistakes | Simple models that underfit |

If the team is not better than the single model, the single model is kept.

### 5.7 Charts

Charts of the final model. Classification: feature importance, confusion matrix (right and wrong answers), ROC curve (AUC), precision-recall, threshold, calibration, learning curve. Regression: residuals (mistakes), prediction error (real vs predicted), feature importance, learning curve. Charts a model can't draw are skipped. The results page explains how to read each chart.

### 5.8 Yes / no cut-off (two-answer problems only)

A yes/no model gives a chance, for example "23% fraud". Normally "yes" means 50% or more. When "yes" is rare, 50% is usually wrong: the model almost never says yes.

| Option | Default | Meaning |
|---|---|---|
| Find the best cut-off (`threshold.optimize`) | on | Tries cut-offs from 1% to 99% on the training rows (cross-validation), never the exam |
| What matters more? (`threshold.metric`) | auto | F1 = balanced; F2 = missing a real case is worse; F0.5 = a false alarm is worse; MCC / Balanced accuracy for very rare answers |
| Or set it yourself (`threshold.value`) | none | e.g. 0.3 |

The cut-off only moves away from 50% when it helps on rows that did not choose it: the training rows are split in two halves many times, a cut-off is picked on one half and must beat 50% on the other half in at least 8 of 10 tries. This makes it a careful check, not a guarantee: it can still keep 50% when a small gain is real, and the exam score is the final word. On small or weak data it often stays at 50%, which is correct.

It never moves for a model that doesn't beat guessing. Every run also scores a "dummy" model that always gives the most common answer. If your model isn't clearly better than that in cross-validation, the results show a red **No real skill** warning and the cut-off stays at 50%: moving it would only make the model say "yes" to everyone, which can look like a fair F1 while it tells nobody apart. After the exam you also get a warning when the exam's AUC range includes 0.5 (a coin flip) or when the model says "yes" to more than 95% of the rows.

**Example.** Credit-card fraud is 0.17% of payments. With the default 50% cut-off, one run raised 93 false alarms in every 100 alarms. The tool chose a cut-off of 11%: now 83% of alarms are real fraud, and 73% of all fraud is caught.

### 5.9 Forecast settings

| Option | Default | Meaning |
|---|---|---|
| Date / time column (`forecast.time_column`) | – | The column with the date of each row |
| Dates are written day first (`data.dayfirst`) | off | As above, for the forecast's date column and the joins |
| Series columns (`forecast.id_column`) | none | Several series in one file: the column(s) saying **which series** a row belongs to. Tick two (store + product) for one series per pair. None = one series. **Never** a column that changes over time like a promotion count or a price: that cuts your series into meaningless pieces (the tool warns loudly, and the pickers don't let one column be in both lists). |
| How far ahead (`forecast.horizon`) | 14 | Steps to forecast (days, if the data is daily). The last this-many steps of each series are the exam. |
| How often is there a value? (`forecast.freq`) | detect | Every hour / day / week / month... **Leave it on "Detect automatically"** unless detection fails. Never pick something finer than your dates (e.g. "Every hour" for daily sales): that makes 23 of every 24 steps empty. The tool stops at once and tells you the right one. A coarser choice (weekly for daily data) adds the days up into weeks. |
| Models to race (`forecast.models`) | 5 models | See [6.3](#63-forecasting-models) |
| Score that picks the winner (`forecast.metric`) | MASE | MASE: each series' error divided by how wrong "repeat the value from one season earlier" was **in that series' own history**, averaged over series; below 1 = smaller misses than that rule made in the past. RMSLE for many series of very different sizes (used by sales competitions). |
| Columns known in advance (`forecast.covariates`) | none | Number columns you also know for the future: planned price, promotion 0/1, holiday 0/1. They can come from other files (5.12). Gaps are filled with the last known value of that series (never a later one); empty values before the first known one become 0, with a note. |
| Allow a team of models (`forecast.ensemble`) | on | A weighted mix of the best models |
| Past periods to test on (`forecast.backtest_windows`) | 2 | How many past periods the race is judged on. More = more reliable, slower, needs longer series. |
| Several rows for the same time (`forecast.aggregate`) | mean | Average, add up, or keep the last |
| Time limit (`forecast.time_limit`) | none | Minutes for the whole race |

**Warnings to take seriously (forecasts).** The results page shows them in yellow:
- *"…% of the rows were combined because they share a series and a date"*: your series columns are probably wrong.
- *"…% of all time steps are empty"*: most values had to be made up; check the series and date columns.
- *"… series stop before the latest date"*: those series are tested on old dates; check the series columns or remove ended series.

### 5.10 Data report and leak warning

After you pick the target, the tool checks the whole file and lists:
- exact duplicate rows,
- columns with the same value everywhere (useless),
- columns more than half empty,
- columns with extreme values (maybe typos or wrong units),
- pairs of columns that move together almost exactly,
- the balance of answers (a bar chart), and a warning if one answer is very rare,
- a long tail in a number target.

None of these stops you. Each line says what to check.

**The leak warning has limits.** It scores one column at a time, so a column **can leak even if it is not flagged**: two columns that only give the answer away together (like `total` and `paid`, where `total - paid` is the unpaid amount you are predicting), or a column that leaks a little less than the warning level. The quick check after upload also looks at the whole file (a preview); the real check runs again on the training rows only. Always ask for each column: *would I know this value before the outcome happens?* The Bike Sharing example (12.6) shows a leak that the warning does not catch.

### 5.11 Hide the exam score (exam lock)

If you try 20 versions and keep the one with the best **exam** score, you have used the exam to choose. Its score is now too optimistic. With the lock, each run shows only its training (CV) score. Compare runs by CV score. When you have chosen, press **This is my final run: show the exam score**, once.

While the lock is on, **nothing** computed from the exam rows is shown anywhere: not the scores, the confidence ranges, the fairness report, the exam examples, the "exam looks different" notes, the forecast chart drawn on the exam period, nor the exam details in the technical log (they are kept apart and appear under **Exam details** after you reveal the score). What you do see: the training (CV) scores, the cut-off (chosen on training rows) and how many rows the exam has. The lock works in the UI and API; on the command line (`dvc repro`) the exam score is always printed.

---

### 5.12 Add columns from other files (joins)

Often the useful information is in **another file**: holidays by date, oil prices by date, store details by store number. A **join** copies those columns into your table by matching rows on columns that both files have.

**In the UI:** section *Add columns from other files* → **Upload a file to join** (this does not replace your main table) → the shared columns are pre-selected as the match → choose the options below. The joined columns then appear in the column pickers (for example as "Columns known in advance").

| Option | Meaning | Example |
|---|---|---|
| File (`path`) | The other CSV | `holidays_events.csv` |
| Match rows on (`on`) | Column(s) in both files | `[date]`, `[store_nbr]`, `[date, store_nbr]` |
| Columns to bring (`columns`) | Which columns to copy. Missing = all. `[]` = none (only the 1/0 column below) | `[cluster, type]` |
| Only rows where (`where`) | Use only some rows of the other file | `{locale: National, transferred: false}` |
| Several rows for one match (`duplicates`) | The other file has 2+ rows for one key (two holidays on one day). `error` (default) stops and asks you; or `first`, `last`, `sum`, `mean`, `count` | `first` |
| 1/0 column (`indicator`) | A new column: 1 if this row had a match, else 0 | `is_holiday` |
| Fill gaps (`fill`) | `ffill` = take the other file's last known value on or before that date (oil has no price on weekends). Dates are compared as real dates, and nothing is copied backwards: days before the file's first value stay empty. `zero` = 0 | `ffill` |
| Prefix (`prefix`) | Put this before the new column names, to avoid clashes | `store_` |

**Rules that protect you:**
- Every row of your table is kept. The row count never changes.
- If the other file has several rows for one match, it **stops and asks** (instead of silently picking one).
- A new column never overwrites one of yours: on a name clash it gets the file name as a prefix, with a note.
- When you **predict**, the same files are joined again automatically, so new rows get the same columns.

**In the UI, good to know:**
- The editor has no "Columns to bring" choice yet (YAML only): all columns of the other file come in, and text columns (like a holiday's description) also show up in the column pickers.
- **Forecasts: "Known in advance"** on a joined file means you will also know its values for the future days you forecast (holidays, planned promotions). Only then can its columns be picked as "Columns known in advance"; ticking it asks you first. Not ticked (the safe default), its number columns are used as **past-only** information: the models see their history, never their future values. Oil prices, transactions or weather belong here.
- If you import a YAML whose joins name file paths, the editor shows them as *"File on the server: …"* instead of an uploaded file. They still work.
- A file you upload to join is also listed under "or use an uploaded file". Don't pick it there; that would make it your main table.

**Does joining always help? No.** It helps when the new column carries information the models don't already have, **in the period you forecast**. In our Store Sales test (12.5), national holidays and oil prices changed nothing, because the 16 test days had no national holiday and promotions already explain most of the changes. Compare runs with and without a join, and keep the join only if the score improves by more than the confidence range.

**Think about time (leakage).** A joined column must be known **at prediction time**. Store details: always known. Holidays: known in advance. Oil price: *not* known for the future in real life (you would need a forecast of it). Daily transactions: only known after the day, so never use them to forecast sales.

In YAML (the word `on` can be written as is; the tool handles YAML's habit of reading it as "true"):

```yaml
data:
  joins:
    - path: data/raw/stores.csv
      on: [store_nbr]
      columns: [cluster]
      prefix: store_
```

## 6. Every model, explained

### 6.1 Classification models (predict a category)

| Id | Model | How it works (simple) | Speed | Good when | Watch out |
|---|---|---|---|---|---|
| `lr` | Logistic Regression | Adds up weighted columns, turns the sum into a chance | fast | A strong, simple start; easy to explain | Misses curved patterns unless you add features |
| `dt` | Decision Tree | A flowchart of yes/no questions | fast | Explaining rules to people | Alone, it memorises (overfits) |
| `rf` | Random Forest | Hundreds of trees, each on random rows and columns; they vote | medium | Almost any table; robust | Big files are slow-ish |
| `et` | Extra Trees | Like Random Forest with more random splits | fast | Like rf, faster | Similar to rf |
| `lightgbm` | LightGBM | Trees built one after another; each fixes the last one's mistakes | fast | Usually the most accurate on tables; big data | Can overfit small data; tune it |
| `gbc` | Gradient Boosting | Like LightGBM, older and slower | slow | Small data | Slow |
| `ada` | AdaBoost | Many tiny trees, focus on hard rows | medium | Clean data | Sensitive to noise |
| `knn` | K-Nearest Neighbours | Copies the answer of the most similar past rows | medium | Small data, few columns | Very slow on big data |
| `nb` | Naive Bayes | Counts how often each value goes with each answer | fast | Text-like data, quick baseline | Assumes columns are independent |
| `svm` | SVM (linear) | Draws the best straight line between answers | fast | Many columns | No probabilities by default |
| `rbfsvm` | SVM (curved) | Draws curved boundaries | slow | Small data with curved patterns | Very slow above ~20,000 rows |
| `ridge` | Ridge Classifier | Logistic-like with a strong brake | fast | Many correlated columns | No probabilities |
| `lda` | Linear Discriminant Analysis | Finds straight boundaries from class averages | fast | Small, clean data | Assumes bell-shaped columns |
| `qda` | Quadratic Discriminant Analysis | Like LDA with curved boundaries | fast | Small data | Unstable with many columns |
| `mlp` | Neural Network | Layers of small units | slow | Rarely needed for tables | Slow; needs scaling; hard to tune |
| `dummy` | Dummy | Always guesses the most common answer | fast | A yardstick: your model must beat it | Not a real model |

### 6.2 Regression models (predict a number)

| Id | Model | How it works | Good when |
|---|---|---|---|
| `lr` | Linear Regression | Weighted sum of columns | Simple start; explainable |
| `ridge` | Ridge | Linear with a brake on big weights | Many related columns |
| `lasso` | Lasso | Linear that can set weights to zero (drops columns) | Many columns, only some useful |
| `en` | Elastic Net | Mix of ridge and lasso | Many related columns |
| `huber` | Huber | Linear that cares less about extreme rows | Some extreme values |
| `br` | Bayesian Ridge | Ridge that also measures its own uncertainty | Small data |
| `dt` | Decision Tree | Flowchart | Explaining |
| `rf` | Random Forest | Many trees, averaged | Almost any table |
| `et` | Extra Trees | Faster forest | Like rf |
| `lightgbm` | LightGBM | Boosted trees | Usually most accurate |
| `gbr` | Gradient Boosting | Older boosted trees | Small data |
| `ada` | AdaBoost | Boosted small trees | Clean data |
| `knn` | K-Nearest Neighbours | Average of similar rows | Small data |
| `svm` | Support Vector Regression | Fits a tube around the data | Small data, curved patterns |
| `mlp` | Neural Network | Layers of units | Rarely needed |
| `dummy` | Dummy | Always predicts the average | Yardstick |

**A good default list:** classification `[lr, rf, et, lightgbm]`, regression `[ridge, rf, et, lightgbm]`. Add `dummy` to see the yardstick in the race.

### 6.3 Forecasting models

| Group | Ids | How they work | Good when |
|---|---|---|---|
| Yardsticks | `seasonal_naive`, `naive` | Repeat last season / last value | Always keep `seasonal_naive` to compare |
| Classic statistics | `ets`, `auto_ces`, `theta`, `dynamic_theta`, `arima`, `npts` | Fit level, trend and season to each series alone | Clean, regular series; few series; fast |
| Many zeros | `croston`, `adida`, `imapa` | Built for demand that is often 0 | Spare parts, slow-selling products |
| LightGBM | `lightgbm`, `direct_lightgbm`, `per_step_lightgbm` | Machine learning on past values, dates and covariates, across all series | Many series; covariates (promotions) |
| Neural networks trained on your data | `deepar`, `tft`, `patchtst`, `tide`, `dlinear`, `feedforward`, `wavenet` | Deep learning across all series | Many long series; with a GPU |
| Zero-shot foundation models | `chronos_bolt_tiny/small/base`, `chronos2_small`, `chronos2` (Amazon), `toto2_small`, `toto2` (Datadog), `timesfm3` (Google) | Pre-trained on billions of time points; they read your history and forecast, no training | Short or few series, or a strong fast baseline. TimesFM 3 and Chronos-2 also use covariates. |

**TimesFM 3 is for non-commercial use only**: Google licenses its weights for testing, research and learning, not for paid work or a live system (see [THIRD_PARTY.md](THIRD_PARTY.md)). It is never chosen unless you pick it.


The race keeps the best one, or a **weighted team** of the best (often the winner).

Note: `auto_ets` is accepted in old settings files but is the same model as `ets` (AutoGluon's ETS already picks the best form), so it is raced only once.

---

## 7. Scores: how to judge a model

### 7.1 Classification scores

Imagine 100 payments: 10 are fraud. The model flags 12; 8 of them are really fraud.

| Score | Question it answers | In the example |
|---|---|---|
| **Accuracy** | How many answers were right? | Misleading when one answer is rare: "never fraud" is 90% right but useless |
| **Precision** | When it says "yes", how often is it right? | 8 / 12 = 67% |
| **Recall** | Of the real "yes" cases, how many did it catch? | 8 / 10 = 80% |
| **F1** | Balance of precision and recall | 0.73 |
| **AUC** | How well does it rank "yes" above "no"? 0.5 = coin flip, 1 = perfect | Does not depend on the cut-off |
| **Macro F1** | F1 for each answer, averaged with equal weight: rare answers count as much as common ones (3+ answers). Plain F1 with 3+ answers is weighted by how common each answer is | 0 to 1 |
| **MCC / Kappa** | Strict all-round score, honest with rare answers | −1 to 1 |

**Which one to choose?**
- Both mistakes cost about the same → **F1**.
- Missing a real case is worse (fraud, disease) → **Recall** to compare models, or "Catch as many as possible" (AUC + F2 cut-off).
- A false alarm is worse (blocking good customers) → **Precision**, or "Avoid false alarms" (AUC + F0.5 cut-off).
- Both answers are common and equally important → **Accuracy**.

### 7.2 Regression scores

| Score | Meaning | Choose when |
|---|---|---|
| **MAE** | Average size of the miss, in the target's unit ("off by ₹2,000") | Default; easy to explain |
| **RMSE** | Like MAE, but big misses count more | Big misses are very costly |
| **R²** | Share of ups and downs explained (1 = perfect, 0 = no better than the average) | To describe, not to choose |
| **MAPE** | Average miss in percent | Values never near zero |
| **RMSLE** | Miss on a log scale; works with zeros | Values of very different sizes |

### 7.3 Forecasting scores

| Score | Meaning |
|---|---|
| **MASE** | Each series' average miss divided by that series' typical miss of "repeat the value from one season earlier" in its own history, then averaged over series. Below 1 = smaller misses than that simple rule made in the past; 0.5 = half. It is not the same as beating "repeat the last season" on the exam: the verdict above the cards checks that directly. |
| **MAE / RMSE / MAPE / RMSLE** | As above |
| **WQL** | Scores the whole likely-low-to-likely-high range |
| **Coverage** | Share of real values inside the 80% range. Close to 80% = an honest range. |

### 7.4 CV score vs exam score

- **CV score** (training, cross-validation): used to pick the winner. Use it to compare runs.
- **Exam score** (test set): the honest final number to report.
- A small difference (2–3%) is normal. A **big** difference (CV much higher) means overfitting or leakage.

### 7.5 The confidence range

Under each exam score you see "likely 0.58 – 0.66". With a different exam, the score would likely land in this range. If two runs have overlapping ranges, they may not really be different. Small exams give wide ranges. Below 30 exam rows, or fewer than 10 rows of the rarer answer, the results say **"too small to trust"**: such a score can be far off by pure luck (2 exam rows can give AUC 1.0 and F1 0.0 at the same time). The range is worked out by re-scoring the exam many times on random re-samples. With a group split it re-samples whole groups (all rows of one customer together), and for forecasts whole series (or blocks of days for a single series), because rows that belong together tend to be right or wrong together; treating them as separate would make the range look too narrow. Hover over the range to see which was used.

---

## 8. Reading the results page

From top to bottom:

1. **Verdict**: one or two sentences in plain words ("right 80% of the time, catches 70% of real survivors").
2. **Warnings** (yellow/red boxes): read them. For example "accuracy is misleading here", "most alarms are false", "possible leak", "the exam rows look different from the training rows".
3. **Yes/no cut-off** box: the chosen cut-off and the comparison with 50%.
4. **Score cards**: each score with its confidence range and a sentence explaining it.
5. **The winning model** and the cleaning steps used.
6. **How the score improved**: before tuning, after tuning, after team-up. If several models were tuned, a table shows each one.
7. **Charts**, each with a short explanation. Click to enlarge.
8. **Fairness** table (if you chose fairness columns): for each group, how often the answer really is "yes", how often the model says "yes", how many real cases it catches. A warning appears when one group is treated very differently. Different rates can be fair when the real rates differ; the table shows both. Small groups are marked "too few rows".
9. **Examples from the exam**: real answer vs predicted, ✅ / ❌.
10. **Use the model on new data**.
11. **Run record**: fingerprints of the data and code, to reproduce the run later.

For forecasts: the verdict compares with "repeat the last season", the cards show MAE, RMSE, MAPE, MASE, RMSLE and coverage, and the chart shows history, what happened, and the forecast with its range.

---

## 9. How to make a model better (tuning guide)

Follow these steps in order. Change **one thing at a time** and compare by **CV score**.

1. **Check for leaks first.** A score that looks too good (AUC 0.99+) usually means a leak. Ignore columns known after the answer.
2. **Pick the right score** ("What matters most?"). Optimising the wrong score gives the wrong model.
3. **Pick the right split.** Repeated customers → group. Data over time → time. Otherwise your score is too optimistic.
4. **Start with Balanced.** Look at the race: if LightGBM or a forest wins clearly, focus on them.
5. **Better columns beat better models.** Ask: what else would a human expert want to know? Add it to the CSV (for example "days since last purchase"). This usually helps more than any setting.
6. **Tune more:** `tune.n_iter: 50`, `tune.top_n: 2`, `search_library: optuna`.
7. **Team-up:** `ensemble.method: blend` or `stack` with `top_n: 3`.
8. **Rare answer?** Keep the cut-off optimisation on. Try `fix_imbalance` only if recall is still too low.
9. **Overfitting?** (CV much higher than training-free tests, or a big CV–exam gap) Use fewer, simpler models, more data, fewer columns, and for trees: smaller `max_depth`, bigger `min_samples_leaf` (rf) or `min_child_samples` (lightgbm).
10. **Underfitting?** (all scores low) Add more informative columns, try LightGBM, more trees, a lower learning rate with more trees.

### 9.1 Model settings that matter most

Set them in **Fixed settings per model** (`compare.model_params`), or let tuning search them.

| Model | Setting | What it does | Typical values |
|---|---|---|---|
| Random Forest (`rf`, `et`) | `n_estimators` | Number of trees. More = steadier, slower | 200–1000 |
| | `max_depth` | How deep each tree may grow. Smaller = simpler | 5–20, or none |
| | `min_samples_leaf` | Minimum rows at the end of a branch. Bigger = less overfitting | 1–20 |
| | `max_features` | Columns tried at each split | `sqrt`, 0.3–0.7 |
| | `class_weight` | Give rare answers more weight | `balanced` |
| LightGBM (`lightgbm`) | `learning_rate` | Size of each step. Smaller = more careful, needs more trees | 0.01–0.1 |
| | `n_estimators` | Number of boosting rounds | 200–2000 |
| | `num_leaves` | Complexity of each tree | 15–127 |
| | `min_child_samples` | Minimum rows per leaf; bigger = less overfitting | 10–100 |
| | `subsample`, `colsample_bytree` | Use a random part of rows / columns per tree | 0.6–0.9 |
| | `reg_lambda` | Brake on big values | 0–10 |
| Logistic Regression (`lr`) | `C` | Freedom of the model. Smaller = stronger brake (simpler) | 0.01–10 |
| | `class_weight` | Weight rare answers | `balanced` |
| KNN (`knn`) | `n_neighbors` | How many similar rows are copied | 5–50 |
| Decision Tree (`dt`) | `max_depth` | Depth of the flowchart | 3–10 |
| Ridge / Lasso | `alpha` | Strength of the brake | 0.01–100 |

---

## 10. Using your model after training

- **Predict a file:** results page → **Use the model on new data** → upload a CSV or Excel (.xlsx) file with the same columns (the answer column is not needed). Columns are checked first: a missing column or text in a number column gives a clear error.
- **Drift warnings:** if new values are far from the training data (a price 80 times bigger, a new category), you get a "please check" note. The prediction still runs.
- **Why this prediction?** Tick **Explain each prediction**. Each row gets 3 reasons, for example `tenure = 2 (+31 pts)`: this value raised the chance of "yes" by 31 percentage points compared with typical values. With the optional `shap` extra, tree models get exact SHAP values.
- **Download:** the .zip has the model, its settings (including the cut-off) and a README with working code.
- **One row at a time (apps):** `POST /api/jobs/<id>/predict-rows` with JSON rows.
- **Put in use:** give the model a name (e.g. `churn`). Apps call `/api/models/churn/predict-rows`. Each answer has a `prediction_id`. Later, send what really happened to `/feedback`. The **Models in use** page then shows real-life quality next to the exam score, and warns when it gets worse. You can switch to a newer run, or go back to an older one, without changing the apps. The name belongs to you (the first person who used it): only you or an admin can change it or send outcomes. Give an app that sends outcomes the name's **feedback key** instead of your own token.
- **Many requests per second:** run the separate model server (`uv run python -m app.serve --model-server --workers 4`).

---

## 11. 19 examples: what to choose and why

Each example shows the situation, the settings (YAML for `params.yaml`; the same options exist in the UI), and **why**. Only the changed parts are shown; everything else keeps its default.

### Example 1: Customer churn (balanced, the classic)
*Telecom customers: will they leave? About 25% leave.*
```yaml
base: {task: classification}
data: {target: churn, drop_columns: [customer_id]}
compare: {models: [lr, rf, et, lightgbm], sort_metric: F1}
tune: {enabled: true, n_iter: 20}
```
**Why:** both mistakes matter (losing a customer vs a wasted discount), so F1. The ID is ignored because it can't help for new customers.

### Example 2: Fraud (very rare answer)
*Card payments: 0.17% fraud. Missing fraud is costly.*
```yaml
data: {target: Class, drop_columns: [Time]}
compare: {models: [lr, rf, lightgbm], sort_metric: AUC, fold: 3}
threshold: {optimize: true, metric: F2}
# tip: add sample_rows: 30000 under data for a quick first look
```
**Why:** accuracy is useless here ("never fraud" = 99.8% right). AUC compares how well models rank risky payments; then the cut-off is set to favour catching fraud (F2). 3 folds because the file is big.

### Example 3: House prices (regression with a long tail)
```yaml
base: {task: regression}
data: {target: SalePrice, drop_columns: [Id]}
preprocess: {transform_target: true}
compare: {models: [ridge, rf, et, lightgbm], sort_metric: MAE}
```
**Why:** a few very expensive houses make the target skewed; `transform_target` works on a log scale and converts back. MAE is easy to explain ("off by ₹3 lakh on average").

### Example 4: Three or more categories
*Which plan will a customer buy: basic, pro, enterprise?*
```yaml
data: {target: plan, stratify: true}
compare: {models: [lr, rf, lightgbm], sort_metric: Macro F1}
```
**Why:** Macro F1 works out F1 for each plan and averages them with **equal** weight, so the rare "enterprise" counts as much as "basic". (Plain F1 with 3+ answers weights each plan by how common it is: a model that never predicts a 2% plan can still score 0.97.) This is what the goal "Do well on every answer, also the rare ones" picks. The yes/no cut-off does not apply to 3+ answers.

### Example 5: Repeated rows per customer (group split)
*Each row is one month of one customer.*
```yaml
data: {target: churned, split: group, group_column: customer_id, drop_columns: []}
```
**Why:** without the group split, the same customer is in training and exam, and the score is too high. The group column is used only for splitting, not as an input.

### Example 6: Data over time (time split)
*Loan applications 2019–2024: will it default?*
```yaml
data: {target: default, split: time, time_column: application_date}
```
**Why:** in real use you predict the future from the past. The exam is the newest 20% of rows. If the score drops a lot compared with a random split, the world changed over time; retrain often.

### Example 7: Small data (under 500 rows)
```yaml
data: {target: outcome, test_size: 0.25}
compare: {models: [lr, rf, et], fold: 10}
tune: {enabled: false}
```
**Why:** with little data, simple models and steady scores matter more. 10 folds make the CV score less noisy; tuning on tiny data mostly fits noise. Expect wide confidence ranges.

### Example 8: Big data (500,000 rows): quick look first
```yaml
data: {target: clicked, sample_rows: 20000}
compare: {models: [lr, lightgbm, et], fold: 3}
tune: {enabled: false}
```
**Why:** you get a rough answer in minutes and see which models are worth it. Then remove `sample_rows` for the full run. Avoid `knn`, `rbfsvm`, `mlp` on big data.

### Example 9: A complaint text column
```yaml
data: {target: escalated, free_text: use}
```
**Why:** words like "refund" or "cancel" may predict escalation. `use` turns words into numbers. If the text does not help, keep the default `drop`.

### Example 10: Fairness check (loan approval)
```yaml
data: {target: approved, sensitive_columns: [gender, age], drop_columns: [applicant_id, gender]}
```
**Why:** the results show approval rates and catch rates per gender and age band. Gender is not used as an input, but other columns can still stand in for it, so you check the outcome.

### Example 11: Best possible accuracy (final model)
```yaml
compare: {models: [lr, rf, et, lightgbm, gbc], sort_metric: F1}
tune: {enabled: true, n_iter: 50, top_n: 2, search_library: optuna}
ensemble: {method: stack, top_n: 3}
```
**Why:** more tries and a team usually add 1–3%. Slower and harder to explain. Use the exam lock while you try versions.

### Example 12: Your own model settings
```yaml
compare:
  models: [rf, lightgbm]
  model_params:
    rf: {n_estimators: 500, min_samples_leaf: 5, class_weight: balanced}
    lightgbm: {learning_rate: 0.03, n_estimators: 800, num_leaves: 31}
```
**Why:** you know good starting values (or a rare answer needs `class_weight: balanced`). Tuning keeps these fixed and searches only the others.

### Example 13: A custom search space
```yaml
compare: {models: [lightgbm]}
tune:
  n_iter: 40
  custom_grid: {num_leaves: [15, 31, 63], learning_rate: [0.02, 0.05, 0.1], min_child_samples: [10, 30, 60]}
```
**Why:** you want to control exactly what is tried. Works when only one model is in the race.

### Example 14: Regression with extreme values
*Delivery times, a few deliveries took 60 days because of errors.*
```yaml
base: {task: regression}
compare: {models: [huber, rf, lightgbm], sort_metric: MAE}
preprocess: {normalize_method: robust}
```
**Why:** MAE and Huber care less about a few extreme rows. Remove outliers only if they are mistakes, not real events.

### Example 15: Forecast one series (daily website visits)
```yaml
base: {task: forecast}
data: {target: visits}
forecast: {time_column: date, horizon: 28, models: [seasonal_naive, ets, chronos_bolt_small, timesfm3]}
```
**Why:** one series is short of data for machine learning; classic statistics and zero-shot models shine here.

### Example 16: Forecast many series with promotions (shops)
```yaml
base: {task: forecast}
data: {target: sales}
forecast:
  time_column: date
  id_column: [store_nbr, family]
  horizon: 16
  covariates: [onpromotion]
  metric: RMSLE
  models: [seasonal_naive, lightgbm, per_step_lightgbm, chronos_bolt_small, timesfm3]
```
**Why:** with many series, LightGBM learns across all of them and uses promotions. TimesFM 3 also uses the covariate. RMSLE treats small and big shops alike.

### Example 17: Spare parts (many zeros)
```yaml
base: {task: forecast}
data: {target: units}
forecast: {time_column: week, id_column: part_id, freq: W, horizon: 8,
           models: [seasonal_naive, croston, adida, imapa, lightgbm], metric: MAE}
```
**Why:** most weeks sell 0; normal models forecast small fractions every week. Croston-type models are built for this. MAPE is not usable with zeros.

### Example 18: Hourly electricity, fast and strong
```yaml
base: {task: forecast}
data: {target: load_mw}
forecast: {time_column: timestamp, freq: h, horizon: 48, backtest_windows: 3,
           models: [seasonal_naive, lightgbm, chronos_bolt_base, timesfm3], time_limit: 30}
```
**Why:** hourly data has daily and weekly patterns; 3 backtests give a steadier choice; the time limit keeps it practical on a laptop.

---

### Example 19: Forecast with holidays and oil prices from other files
```yaml
base: {task: forecast}
data:
  target: sales
  joins:
    - {path: data/raw/store-sales/holidays_events.csv, on: [date], where: {locale: National, transferred: false},
       columns: [], duplicates: first, indicator: is_national_holiday, known_in_advance: true}
    - {path: data/raw/store-sales/oil.csv, on: [date], fill: ffill}      # not known in advance: past-only
forecast:
  time_column: date
  id_column: [store_nbr, family]
  horizon: 16
  covariates: [onpromotion, is_national_holiday]
  metric: RMSLE
  models: [seasonal_naive, ets, lightgbm, chronos_bolt_small, timesfm3]
```
**Why:** national holidays change shopping a lot, and the holiday file has them. The join adds a 1/0 column; because holidays are in the calendar ahead of time, the join is marked `known_in_advance: true` and the column is a "column known in advance". Oil prices are **not** known in advance (nobody knows next week's price), so the oil join keeps the default: the models see past oil prices only. Marking oil as known in advance would let the exam use the real future prices, and the score would look better than your forecasts can be; the tool refuses it. The full file is `examples/store_sales_joined.yaml`.
**What happened when we tried it:** RMSLE 0.410 with the joins vs 0.409 without, which is the same within noise (see 12.5 for why). (Re-measured in December 2026 with oil as past-only: 0.4102, the same as when oil was wrongly used as known in advance.) A useful lesson: test whether an extra file really helps before keeping it.

## 12. Kaggle datasets to practise with

Download each file from Kaggle (you need a free account; for competitions, click "Join" or "Late submission" once to accept the rules). Upload the CSV in the UI, or put it in `data/raw/` and use the settings below.

### 12.1 Titanic: who survived? (classification, small)
- **Link:** https://www.kaggle.com/c/titanic (file `train.csv`, 891 rows)
- **Learn:** basic classification, ignoring ID-like columns, fairness.
```yaml
data: {target: Survived, drop_columns: [PassengerId, Name, Ticket, Cabin], sensitive_columns: [Sex]}
compare: {models: [lr, rf, et, lightgbm], sort_metric: F1}
```
- **What to expect:** AUC about 0.83, F1 about 0.73 (our test run: 0.829 / 0.733; it was 0.825 / 0.742 before empty ages were filled with the median instead of the mean). The fairness table shows a huge difference between women and men, because survival really was very different ("women and children first").

### 12.2 Telco Customer Churn (classification, medium)
- **Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn (7,043 rows)
- **Learn:** churn, a cut-off below 50%, text that should be numbers.
```yaml
data: {target: Churn, drop_columns: [customerID, TotalCharges]}
compare: {models: [lr, rf, lightgbm], sort_metric: F1}
```
- **What to expect:** AUC about 0.84, F1 about 0.61, cut-off about 0.33. `TotalCharges` has blank text cells; it is dropped here (it is almost tenure × monthly charges).

### 12.3 Credit Card Fraud (classification, very rare answer, big)
- **Link:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (284,807 rows, 0.17% fraud)
- **Learn:** imbalance, why accuracy lies, the cut-off, quick look.
```yaml
data: {target: Class, drop_columns: [Time]}
compare: {models: [lr], fold: 3, sort_metric: AUC}
threshold: {metric: F1}
```
- **What to expect:** AUC about 0.96; with the chosen cut-off (~0.11) precision about 83% and recall about 73%. Try `sample_rows: 30000` first: 11 seconds, but only ~10 fraud cases in the exam, so the scores are rough.

### 12.4 House Prices (regression)
- **Link:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques (file `train.csv`, 1,460 rows, 80 columns)
- **Learn:** regression, a skewed target, many columns with gaps.
```yaml
base: {task: regression}
data: {target: SalePrice, drop_columns: [Id]}
preprocess: {transform_target: true}
compare: {models: [ridge, rf, et, lightgbm], sort_metric: RMSLE}
```
- **What to expect:** the data report lists columns that are mostly empty (PoolQC, Alley, Fence...). We have not run this dataset ourselves, so compare your runs by their RMSLE (the competition's score; lower is better) rather than against a number from here.

### 12.5 Store Sales (forecasting, many series)
- **Link:** https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data (file `train.csv`, 3 million rows, 1,782 series)
- **Learn:** forecasting many series, covariates, foundation models, missing days.
- **Settings:** `examples/store_sales.yaml` (series = store + product family, 16 days, `onpromotion`, RMSLE), and `examples/store_sales_joined.yaml` (plus national holidays and oil prices joined from the other files in the zip).
- **What to expect:** stores are closed on 25 December, so 4 days per series are filled automatically. Top Kaggle scores are about 0.38 RMSLE, but on a different 16 days.

**Our results** (laptop CPU, 16 GB). The default models are seasonal naive, ETS, LightGBM and Chronos-Bolt small;
`examples/store_sales.yaml` adds **TimesFM 3**, which is opt-in and for **non-commercial use only** (Google's license):

| Run | Test RMSLE (2017-07-31 to 08-15) | vs "repeat last week" | Time |
|---|---|---|---|
| Default models, `store_nbr + family`, `onpromotion` | **0.457** | about 23% better | 6 min |
| + TimesFM 3 (non-commercial) | **0.409** | about 30% better | 8 min |
| + TimesFM 3 + national holidays (known in advance) + oil prices (past-only), joins | 0.410 | about 30% better | 12 min |
| Mistake: `store_nbr + onpromotion` as series | 0.96 | 2.4× **worse** | 35 min |
| Mistake: "How often" = every hour | no score (all empty) | – | 20 min wasted |

When it was in the race, TimesFM 3 was the best single model every time (about three quarters of the winning team). Both mistakes are now caught before training.

**Try it in the UI, step by step:**
1. Unzip the competition download into `data/raw/store-sales/`. Upload `train.csv` as your table.
2. Column to predict: `sales`. Problem type: **Forecast**. Switch to **All options**.
3. Forecast settings: date column `date`; series columns ✅ `store_nbr` ✅ `family`; how far ahead `16`; how often: **Detect automatically**; score: **RMSLE**; models: Repeat the last season, ETS, LightGBM on past values, Chronos-Bolt small, TimesFM 3.
4. *Add columns from other files* → **Upload a file to join** → `holidays_events.csv`. Several rows for one match: **Keep the first**; 1/0 column: `is_national_holiday`; only rows where: `{"locale": "National", "transferred": false}`; prefix: `holiday_`; tick **Known in advance** (answer *OK*: holidays are in the calendar).
5. Upload `oil.csv` the same way; fill gaps: **Last known value**. Leave **Known in advance** unticked: oil prices are used as past-only information.
6. Columns known in advance: ✅ `onpromotion` ✅ `is_national_holiday` (`dcoilwtico` is not offered: it is past-only). Start.
7. **Predict the real future (Aug 16–31, 2017):** put Kaggle's `test.csv` rows after `train.csv`, with `sales` empty, then upload that file in *Use the model on new data*. You get 28,512 forecasts (1,782 series × 16 days) with a likely low and high; holidays and oil are joined again automatically. Make the file with:
   ```bash
   python -c "import pandas as pd; a = pd.read_csv('train.csv'); b = pd.read_csv('test.csv'); b['sales'] = None; pd.concat([a, b[a.columns]]).to_csv('store_sales_future.csv', index=False)"
   ```
8. Optional: join `stores.csv` on `store_nbr` (prefix `store_`) to see the name-clash protection and the store details.

### 12.6 Bike Sharing Demand (regression or hourly forecast, with a leak lesson)
- **Link:** https://www.kaggle.com/c/bike-sharing-demand (file `train.csv`, 10,886 hourly rows)
- **Learn:** leakage, and why you must think and not only trust the check. `count = casual + registered`: both columns are only known after the hour is over, so they give the answer away.
```yaml
base: {task: regression}
data: {target: count, drop_columns: [datetime], leakage_check: warn}
compare: {models: [ridge, rf, lightgbm], sort_metric: RMSLE}
```
- **What to expect:** look at the leakage check after picking the target. `registered` will be at or near the top with a very high score. It may stay just under the 0.98 flag level, because alone it is not *perfect* (casual is missing). Train once with it and once with `drop_columns: [datetime, casual, registered]`: the first score looks amazing and is useless in real life; the second is honest. This is the lesson: a column can leak even when the check does not flag it.
- **Then try it as a forecast** (the natural way for this data, and the hour of day is used automatically): `task: forecast`, `time_column: datetime`, `freq: h`, `horizon: 48`, and `drop_columns` is not needed (only the target, date and covariates are used). Note: the train file only has days 1–19 of each month (the other days are Kaggle's test), so about a third of the hours are gaps that get filled in. Treat this forecast as practice; the store-sales data (12.5) is the better forecasting test.

---

## 13. Problems and fixes

| What you see | What it means | What to do |
|---|---|---|
| "Possible leak" | A column alone predicts the answer almost perfectly | Check if it is known before the answer. If not, ignore it. |
| Accuracy high, but "ignore accuracy here" | One answer is rare; "always no" scores high | Judge by recall, precision, F1 |
| "Most alarms are false" | Low precision | Use F1 or "Avoid false alarms"; turn off class balancing |
| CV score much higher than exam score | Overfitting, a leak, or the wrong split | Check leaks; use group/time split; simpler models |
| Very wide confidence ranges | The exam is small | More data, or accept the uncertainty |
| "The exam has only N rows, too small to trust" | Too few exam rows, or too few of the rarer answer | More data, or a larger exam share (`test_size`) |
| "could not work out how often the date repeats" | Irregular dates | Set "How often is there a value?" (e.g. Every day) |
| "forecasting needs the optional time-series libraries" | The extra is not installed | `uv sync --extra timeseries` |
| "missing column(s) the model was trained on" when predicting | The new file lacks a column | Add the column (same name) |
| "should be a number but has text" | Text like "n/a" in a number column | Clean those cells (empty is fine) |
| "unknown model id(s) [...]" | A model name is misspelt, or belongs to the other problem type (e.g. `gbr` is regression) | Use an id from the list in the message (section 6) |
| "has only one answer" / "is empty in every row" | The column to predict can't teach anything | Check the file, or pick another column |
| "has only N different values (groups)" | Group split with fewer training groups than folds | Lower "Folds", or use a column with more groups |
| "No real skill" (red) | The best model is no better than always giving the most common answer | Check the target and columns; don't use the model |
| "None of the chosen models could be trained" | Every model failed; the message names the cause and the first error | Follow the hint in the message |
| "Please check: ... outside the range seen in training" | Drift | Check units and the data source |
| Training is very slow | Big data, slow models | Quick look (`sample_rows`), fewer models, 3 folds, time limits |
| "This server needs your access token" | Login is on | Ask your admin for a token (`scripts/users.py`) |
| A change does not show in the UI | The server was started before the update | Restart the server, then refresh the page. A running training keeps going during the restart and is picked up again |
| "…% of the rows were combined…", "…series stop before the latest date" | The series columns are probably wrong (forecast) | Use the columns that say which series a row belongs to (e.g. store + product), never a count or price |
| "…has N extra row(s) for the same [date]" | The joined file has several rows for one match | Choose "Several rows for one match": first, sum, count... |
| "can't be a series column AND a column known in advance" | One column in two roles | Keep it in only one list |
| "no model could be scored on the past periods" | Almost all values were empty (wrong frequency, date column or series columns) | Read the yellow warnings of the first step; usually set "How often" back to "Detect automatically" |
| A join made no difference to the score | The new columns carry no new information for the forecast period | Normal. Keep the simpler run (see 5.12) |
| "'How often is there a value?' is set to 'h', but your dates are about one per 'D'" | The chosen frequency is finer than your data (e.g. every hour for daily sales) | Set it to the suggested one, or leave it on "Detect automatically" |

**Still stuck?** Open the run's technical log (bottom of the run page). The last lines usually say what went wrong. The [reference](REFERENCE.md) has every setting in full detail, and [LIMITATIONS.md](LIMITATIONS.md) lists what Candor can't do yet. Found a bug? Open an issue: https://github.com/sahilsnghai/candor-ml/issues
