# Known limits

Candor tries to tell you the truth about your model, and that includes the truth about Candor. These are the
things it does **not** do well, or does not do at all, today. Each one says what it means for you and what you can
do about it. Ideas for fixing them are in the [roadmap](ROADMAP.md).

**In short:** Candor gives you a quick, honest first model for **one clean table**. Before you rely on a model for
real decisions, have someone who knows the data look at it, especially with dates, repeated customers, rare
answers or sensitive columns.

---

## What goes in

### One clean table, prepared by you
Candor starts from a table that already has one row per thing you want to predict and a column with the answer.
Deciding the question ("does churn mean 30 or 90 days without a purchase?"), cleaning, and combining many tables
happen before Candor.
- **What this means for you:** the hardest part of a real project, getting the right table, is still your job.
- **Workaround:** build the table in a spreadsheet, SQL or pandas first. Other files can be added by matching
  columns (holidays, store details: "Add columns from other files"), but only one row per match.

### Only tables: no images, text understanding, clustering or anomaly detection
Supported: yes/no and multi-answer classification, number prediction (regression) and forecasting over time.
Free text is only used as word counts.
- **What this means for you:** reviews, emails, photos or "find unusual rows" problems need another tool.
- **Workaround:** turn text into numbers yourself (length, a sentiment score, keywords) and add them as columns.

---

## How far you can trust the checks

### The leak check looks at one column at a time
A "leak" is a column that gives the answer away, for example a `refund_date` when predicting refunds. Candor
flags a column when it alone predicts the answer almost perfectly. It misses leaks spread over two columns (like
`total` and `paid`, where `total - paid` is the answer), and leaks that are strong but not almost perfect.
- **What this means for you:** "no leak found" does not prove there is no leak. A score that looks too good to be
  true usually is.
- **Workaround:** for every column, ask "would I know this value at the moment I make the prediction?" Drop the
  ones you wouldn't (`drop_columns`). The Help page has a lesson on this (section 5.10).

### The drift check looks at one column at a time
When you predict new rows, Candor warns about values the model never saw in training (a price in a different
currency, a new product category, a column that is suddenly empty). It misses changes in how columns relate to
each other, slow changes that stay inside the old range, and it can't tell whether a change matters to the model.
- **What this means for you:** no drift warning does not mean the world hasn't changed.
- **Workaround:** send real outcomes back (see "Monitoring" below) and watch live quality. Retrain on recent data
  from time to time.

### "Why this prediction" reasons are approximate
The top 3 reasons per row are found by swapping one column at a time for a typical value. Effects that only show
up when two columns change together get split between them or missed, and closely related columns can share or
swap the credit.
- **What this means for you:** good enough to explain a prediction to a person, not for an audit.
- **Workaround:** for tree models, install the SHAP extra (`uv sync --extra shap`) and pick "exact" reasons. The
  results say which method was used.

### The fairness report only describes gaps
It compares results per group (for example per gender) on the exam rows, one column at a time. It doesn't look at
combinations ("older women"), small exams give few groups with enough rows, and it doesn't fix anything.
- **What this means for you:** a clean fairness table is not proof of a fair model.
- **Workaround:** use a bigger exam (`test_size`), check the groups that matter to you, and ask someone with
  domain knowledge to judge the gaps.

### The exam lock only protects you if you use it
Choosing between many runs by their exam score quietly turns the exam into training data, and the score looks
better than it is. The lock (hide the exam score until you pick your final run) is something you switch on. The
command line (`dvc metrics show`) always shows the exam score. The "you have looked at many exam scores" reminder
counts runs on the same uploaded file, even if they used different exam rows.
- **What this means for you:** if you compare runs by exam score, the winner's score is too optimistic.
- **Workaround:** tick "Hide the exam score until I pick my final run" before you start trying variants, compare
  by the training (cross-validation) score, and reveal the exam once.

---

## Forecasting

- **Covariates must be numbers.** Text columns (store type, city) can't be passed to the models yet.
  *Workaround:* turn them into numbers (one 1/0 column per value) before uploading.
- **Past-only information only comes from joined files.** A column of your main table that you won't know in
  advance (like the number of visitors) can't be marked as past-only yet. *Workaround:* move it to a separate file
  and join it without "Known in advance".
- **One forecast horizon per model, and no totals across levels** (shop totals vs product level don't add up
  automatically). *Workaround:* train one run per level.
- **The exam is one window** (the last `horizon` steps), so with few series its score is noisy.
  *Workaround:* look at the backtest scores too, and use more series or a longer history.
- **Neural models trained on your data** (DeepAR, TFT, PatchTST, WaveNet) are slow on a normal computer.
  *Workaround:* start with the classic and zero-shot models; they are fast and often as good.
- **No fairness, drift or per-row reasons for forecasts** yet.
- **The join editor in the UI joins every column of the other file.** *Workaround:* pick columns with `columns:`
  in YAML settings.
- **TimesFM 3 is for non-commercial use only** (Google's license for its weights). Candor never picks it for you;
  see [THIRD_PARTY.md](THIRD_PARTY.md).

---

## Running it

### Big data is slow
Candor runs on one computer. The time budget is checked between models, so one slow model can run past it, and
picking the yes/no cut-off trains the final model a few more times.
- **What this means for you:** a few hundred thousand rows are fine; many millions are slow.
- **Workaround:** start with "Quick look" (`sample_rows`), choose fast models, set `tune.time_limit`, and lower
  `threshold.max_rows`.

### One computer, one database file
Jobs are stored in one SQLite file in `storage/`. Several workers on the same computer can share it; several
computers can't.
- **What this means for you:** Candor is not a cluster.
- **Workaround:** run it on one machine. A running training survives a server restart; only a crash of the
  training process itself restarts that stage.

### Accounts are basic
A users file, one token per person and three roles (admin, editor, viewer). No single sign-on, no password reset
(an admin gives you a new token), and no sharing of one run with one other person.
- **What this means for you:** fine for you alone or a small trusted team, not for an organisation.
- **Workaround:** keep the default (this computer only), or switch login on and put HTTPS in front of it if others
  use it.

### Monitoring needs real outcomes sent back
Live quality is only known for predictions whose real answer you send back (`/feedback`). Predictions made from a
run's own page (not a model "in use") are not logged, and there are no email or chat alerts.
- **What this means for you:** without outcomes, Candor can't tell you that a model got worse.
- **Workaround:** put the model in use, keep the `prediction_id` of each prediction, and send the real outcome
  later. Warnings show on the Models in use page.

### Pinned to PyCaret 3.3
Classification and regression run on PyCaret 3.3, which needs Python 3.11 and older versions of scikit-learn,
numpy and pandas. Four PyCaret bugs needed workarounds.
- **What this means for you:** install Candor in its own environment (`uv sync` does this), not next to newer
  libraries.
- **Workaround:** use Docker, or the `uv` environment from the quick start.

### The browser tests cover the main path only
The automated UI tests drive a guided run, the forecast form, the join editor, the Models in use page and Help.
The compare page, prediction upload in the UI, the per-model settings editor and phone layouts are not tested
automatically.
- **What this means for you:** those parts are more likely to have small bugs.
- **Workaround:** please [report them](https://github.com/sahilsnghai/candor-ml/issues).
