# Known issues and open work

Open items, most important first. Each one says what can go wrong, so you can judge the risk. Fixed items move to [ARCHIVE.md](ARCHIVE.md). Origin: the [project review](REVIEW.md).

Severity: 🔴 can give wrong results · 🟠 limits real use · 🟡 nice to have

---

## Review 2026-12-14

From the independent review in [reviews/REVIEW-2026-12-14.md](reviews/REVIEW-2026-12-14.md) (finding numbers in brackets). Status values: Open → Fixed (commit) / Not reproduced / Won't fix (with reason). Fixed items stay here until the next release, then move to [ARCHIVE.md](ARCHIVE.md).

### Configuration

### CFG-1 · Medium · Fixed
**Problem:** [owner request] Runtime settings (storage folder, data folders, host, port, upload limit, parallel jobs, users file, CORS, cleanup, MLflow, model cache) are scattered over environment variables read in several files, with defaults hard-coded; there is no single file to configure a deployment.
**Proof:** `app/main.py` and `app/model_server.py` read `AUTOML_*` env vars at import; `run.sh` hard-codes the port; paths are built from the code folder.
**Fix plan:** `src/settings.py` (shared by the CLI and the server) loads `configuration.json` (repo root, or the file named by `AUTOML_CONFIG`): built-in defaults < file < `AUTOML_*` env vars. Every runtime setting lives there, with a documented example file `configuration.example.json`. `app/main.py`, `app/model_server.py`, the launcher, scripts and Docker read it. Unknown keys and wrong types stop the server with a plain message. ML settings stay in `params.yaml`.
**Done when:** every runtime setting can be set in `configuration.json`; env vars still override; unknown keys / wrong types are refused; README documents each key.
**Test:** `tests/test_config_file.py::test_file_then_env_precedence`, `::test_unknown_key_refused`, `::test_storage_and_data_dirs_from_file`

### Security and multi-user

### SEC-1 · Critical · Fixed
**Problem:** [#1] Through the API, `data.raw_path` and `data.joins[].path` accept any path on the server. Anyone who may train can read any CSV on the machine (and the first line of any text file), including another person's uploaded data.
**Proof:** Review: a secrets CSV joined by a key column showed `'values': ['sk-live-123456', 'hunter2']` in `GET /api/jobs/<id>/schema`; a join on `/etc/passwd` failed with "Its columns are: ['##']"; training on another editor's file by `raw_path` worked although `GET /api/datasets/<id>` gives 404. Code: `app/main.py` `resolve_joins` and the `else` branch of `build_params`.
**Fix plan:** One function `allowed_path()` in `app/main.py`: paths are `resolve()`d (symlinks followed) and accepted only inside `storage/datasets/` (and then only when the user may see that dataset) or the `data_dirs` of `configuration.json` (default `data/`). Admins may use other paths only with `allow_any_path_for_admins: true`. Also found: a `dataset_id` in the body of `/api/train` was not ownership-checked (`visible_dataset()` now checks it). Errors for refused paths never show file contents. The CLI is unchanged.
**Done when:** API/UI only accept dataset ids the user owns or paths inside the allowed folders; absolute, `../`, symlink, other user's dataset path and `/etc/passwd` are refused with a plain message that shows no file content; admins need the server setting; the CLI still reads local paths.
**Test:** `tests/test_security.py::test_paths_outside_allowed_folders_are_refused`, `::test_other_users_dataset_by_path_is_refused`, `::test_admin_needs_server_setting_for_other_paths`, `::test_cli_still_reads_local_paths`

### SEC-2 · Critical · Fixed
**Problem:** [#3] Any editor can promote their run over another person's model name in the registry (the owner then cannot retire it), and anyone can send fake outcomes to any model's `/feedback`.
**Proof:** Review: Alice promoted `churn`; Bob promoted his dummy run as `churn` v2; Alice's retire was refused; Alice's app then predicted with Bob's job. `registry_promote` checks who owns the run, not who owns the name.
**Fix plan:** The name belongs to the person who first promoted it (`registry_owner` table, filled from the first version for existing names). Only the owner or an admin may promote, retire or roll back. Feedback is accepted from the owner, an admin, or a per-name feedback key (`POST/DELETE /api/registry/{name}/feedback-key`, stored hashed) sent as `X-Feedback-Key`.
**Done when:** editor B gets 403 for promote / retire / rollback / feedback on A's name; A and an admin can; a valid feedback key works, a revoked one does not.
**Test:** `tests/test_security.py::test_registry_name_belongs_to_first_promoter`, `::test_existing_names_get_their_first_promoter_as_owner`, `::test_feedback_needs_owner_admin_or_key`

### SEC-3 · High · Fixed
**Problem:** [new] Nothing stops or warns you when the server is reachable on a network with login switched off: everyone who can reach the port is an admin.
**Proof:** `run.sh` and the docs start uvicorn without a host check; `Users.resolve` returns the local admin for every request when no users exist.
**Fix plan:** A small launcher `python -m app.serve` (used by `run.sh`, docs and Docker) that defaults to `127.0.0.1`, refuses a non-loopback host when login is off unless `--insecure` / `insecure_network: true`, and then prints a loud warning. For plain `uvicorn` users the servers refuse requests from other computers while login is off (the client address is checked on every request), and the UI shows a red banner (`/api/health` → `insecure_network`).
**Done when:** default host is 127.0.0.1 everywhere; non-loopback + no login refuses to start without the opt-in; with the opt-in a warning is printed and the UI shows a banner.
**Test:** `tests/test_security.py::test_default_host_is_this_computer_only`, `::test_launcher_refuses_open_network_without_login`, `::test_requests_from_other_computers_refused_without_login`, `::test_insecure_banner_flag`

### SEC-4 · Medium · Fixed
**Problem:** [review: UNVERIFIED] The login cookie may allow cross-site request forgery (another web site making your browser send requests to this server).
**Proof:** Investigated: the UI set `automl_token` with `document.cookie` (`SameSite=Strict` but not `HttpOnly`, and SameSite treats other ports of the same host as the same site); the server never checked `Origin`. Worse with login off (default): a cross-site form POST (a "simple" request, no CORS preflight) to `/api/storage/cleanup?days=1&dry_run=false` or `/api/jobs/<id>/cancel` was accepted (test `test_cross_origin_post_without_login_is_rejected` returned 200 before the fix).
**Fix plan:** The server sets the cookie itself (`POST /api/auth`) with `HttpOnly`, `SameSite=Strict` and `Secure` over HTTPS; state-changing requests with a cookie (not an `X-API-Key` header) must have an `Origin`/`Referer` matching the server or `AUTOML_CORS_ORIGINS`.
**Done when:** cookie flags set by the server; a cross-origin POST with the cookie is rejected (403); same-origin and header-token requests work.
**Test:** `tests/test_security.py::test_login_cookie_flags`, `::test_cross_origin_post_with_cookie_is_rejected`, `::test_cross_origin_post_without_login_is_rejected`

### Exam (test set) honesty

### EXAM-1 · Critical · Fixed
**Problem:** [#2] The exam lock leaks test scores: the run log prints `TEST SCORES`, the classification report and `FAIRNESS:` lines; the forecast plot is drawn from the exam rows; several test-derived summary keys are not hidden.
**Proof:** Review: locked Titanic run, `/results` had `test_scores: None` but `/logs` showed `TEST SCORES: {'accuracy': 0.8101, ... 'auc': 0.8252}` (also for a viewer). Missing from `TEST_ONLY_SUMMARY_KEYS`: `baseline_mae`, `test_drift`, `test_class_counts`, `positive_rate`, `majority_baseline_accuracy`, `test_rows`, `threshold_used`. `forecast.png` listed and served while locked.
**Fix plan:** Evaluate writes its human-readable output to `reports/exam_log.txt` (not the shared log); `/logs` appends it only when unlocked. Test-only summary keys are listed in one place (`TEST_ONLY_SUMMARY_KEYS`, now complete) and filtered from `/results`, `/jobs`, `/compare`, `/monitor`. Exam plots go to `reports/exam_plots/`, served only after unlock. The zip bundle and schema carry no test numbers.
**Done when:** for a locked run no test-derived number appears in `/logs`, `/results`, `/jobs`, `/jobs/{id}`, `/plots`, `/compare`, `/schema`, the bundle zip, `/monitor` or `/predictions`; after unlock they appear.
**Test:** `tests/test_exam_lock.py::test_locked_run_leaks_nothing`, `::test_unlock_shows_the_exam`, `::test_older_runs_without_exam_keys_are_still_hidden` (fast, fake run), `::test_exam_lock_sweep_real_run` (slow, real run). Note: the exam's row count stays visible (its size, not a score; ingest prints it anyway), and MLflow (opt-in, your own server) still receives test scores.

### EXAM-2 · Medium · Fixed
**Problem:** [CLAUDE.md rule 2] Four places use all rows (including the exam rows) before the split: (a) the UI "Ignore these columns" button acts on a whole-file leak check; (b) free-text columns are detected before the split; (c) join `fill: ffill/bfill` runs over all rows; (d) forecast covariate `bfill` runs before the exam split.
**Proof:** Review section 5: `app/main.py` `dataset_checks` + `form.js:461`; `src/ingest.py:88`; `src/checks.py:779-780`; `src/forecasting.py:180-182`.
**Fix plan:** (a) the UI check is labelled a whole-file preview, and its button now turns on `leakage_check: drop` so ingest decides again on the training rows; (b) free text is detected on the training rows after the split; (c) join `ffill` becomes an "as of" lookup in the joined file itself (its last known value at or before each row's key), so no row of your table, exam rows included, is used to fill another (DATA-2); (d) covariate gaps are filled forward only, per series, with leading gaps → 0, so exam values never reach training rows.
**Done when:** each decision is made from training rows only; changing only exam rows does not change it.
**Test:** `tests/test_ui.py::test_leak_button_lets_the_training_rows_decide` (a), `tests/test_test_rows.py::test_free_text_decided_on_train_rows`, `::test_free_text_still_found_and_dropped_from_both_parts` (b), `tests/test_joins.py::test_join_fill_never_uses_table_rows` (c), `tests/test_forecast.py::test_covariate_gaps_never_filled_from_the_future` (d)

### EXAM-3 · Low · Fixed
**Problem:** [#19] No warning for tiny exams: 2 test rows gave AUC 1.0 / F1 0.0 with no warning.
**Proof:** Review: 40 rows, `test_size: 0.05`.
**Fix plan:** Evaluate adds a warning (shown with the results) below 30 exam rows or fewer than 10 rows of the rarer class; the confidence-range text says the exam is too small to trust.
**Done when:** the results show the warning in those cases and not otherwise.
**Test:** `tests/test_checks_review.py::test_small_exam_warning`, `tests/test_pipeline.py::test_tiny_exam_is_flagged` (slow)

### Data correctness

### DATA-1 · High · Fixed
**Problem:** [#5] Mixed date formats silently drop rows: pandas guesses one format from the first value and the rest become empty.
**Proof:** Review: 300 rows in 3 formats with `split: time` → "removed 200 rows whose 'when' could not be read". Run completed.
**Fix plan:** `parse_time` reads with `format="mixed"` and an optional `data.dayfirst`; if more than 5% of non-empty values still can't be read, the run stops with a plain message and 3 example values. Used by the split, the forecast ingest and join keys.
**Done when:** 300 rows in 3 formats all parse; >5% unreadable stops with examples.
**Test:** `tests/test_checks_review.py::test_mixed_date_formats_all_read`, `::test_unreadable_dates_stop_the_run`, `::test_a_few_unreadable_dates_are_removed_with_a_note`, `::test_dayfirst_option`, `::test_join_keys_in_mixed_formats`, `::test_dayfirst_is_validated`, `::test_ingest_keeps_every_row_with_mixed_dates`

### DATA-2 · High · Fixed
**Problem:** [#4] Join `fill: ffill` sorts the keys as text (wrong order for non-ISO dates) and then runs `bfill`, copying later values into earlier rows.
**Proof:** Review: oil {1/2: 2, 1/9: 9} gave 1/10/2024 → 2.0 (should be 9.0); ISO 01-01..01-04 got 999 from 01-05. `src/checks.py:779-780`.
**Fix plan:** `fill: ffill` becomes an as-of lookup in the joined file (`checks._fill_as_of`, `pd.merge_asof` on the parsed date, `by` the other matching columns): the last non-empty value on or before each row's key; leading gaps stay empty with a note. No other rows of your table are used, so it is the same per split (EXAM-2c).
**Done when:** US-format dates fill from the right earlier date; leading gaps stay empty; no value from a later key reaches an earlier row.
**Test:** `tests/test_joins.py::test_ffill_sorts_real_dates_not_text`, `::test_ffill_leaves_leading_gaps_empty`, `::test_ffill_skips_empty_values`, `::test_ffill_per_other_key`, `::test_join_fill_never_uses_table_rows`

### DATA-3 · Medium · Fixed
**Problem:** [#10] The time split cuts inside a date: rows of the same date land in train and test, so "train is everything before X" is false.
**Proof:** Review: 7 rows/day, `test_size: 0.25`: 2024-01-08 had 3 rows in train, 4 in test. `src/checks.py:139-142`.
**Fix plan:** Cut on a time boundary (all rows of the cut time go to test); report the real test share when it differs from `test_size`.
**Done when:** no time value is in both train and test; the note is true; the real share is reported.
**Test:** `tests/test_checks_review.py::test_time_split_never_splits_a_date`, `::test_time_split_with_one_date_only_is_refused`

### DATA-4 · Medium · Fixed
**Problem:** [#14] A header-only CSV gives HTTP 500 and leaves a dataset folder behind.
**Proof:** Review: `ValueError: Out of range float values are not JSON compliant` (missing_pct NaN for 0 rows).
**Fix plan:** Reject 0-row and unreadable files with 400 and a plain message; remove the folder after ANY failure (also unexpected ones).
**Done when:** header-only, empty and binary files → 400; no folder left.
**Test:** `tests/test_api.py::test_bad_uploads_give_400_and_leave_nothing`

### DATA-5 · Medium · Fixed
**Problem:** [#16] An integer column with a unique value in every row (more than 20 rows) is marked as an ID and pre-ignored, including real measurements on small files.
**Proof:** `app/main.py` `profile`; `form.js:192`.
**Fix plan:** "Unique in every row" marks an ID only for text columns, or for columns whose name looks like an ID.
**Done when:** a unique integer measurement column is not pre-ignored; `customer_id` and unique text codes still are.
**Test:** `tests/test_api.py::test_unique_numbers_are_not_ids`

### ML-6 · High · Fixed
**Problem:** [ISSUES FC-1, review "must fix"] Joined forecast columns (oil price, transactions) can be ticked as "known in advance" and then use the real future values in the exam.
**Proof:** ISSUES FC-1; review section 6. `forecast.covariates` accepts any joined column.
**Fix plan:** Each join gets `known_in_advance` (default false). Joined columns not known in advance are passed to AutoGluon as past-only covariates, never as known covariates; validation refuses them in `forecast.covariates` with a plain message; the UI asks a clear question before a join is marked known in advance. Example 19 / Store Sales docs updated.
**Done when:** an unknown-in-advance joined column never appears in the known-covariates list; it is used as a past-only covariate instead.
**Test:** `tests/test_forecast.py::test_joined_columns_are_past_only_unless_known_in_advance`, `tests/test_joins.py::test_api_refuses_unknown_joined_column_as_known_in_advance`, `::test_forecast_with_joined_holidays_and_prices_and_wrong_series_warning` (slow: AutoGluon's known covariates exclude oil; ingest refuses oil as known), `tests/test_ui.py::test_join_editor_and_exclusive_pickers` (the question before ticking)

### ML honesty

### ML-1 · High · Fixed
**Problem:** [#7] A no-skill model is shown as fine: a dummy model (AUC 0.50) had its cut-off moved to 0.38, said "yes" to everyone, scored F1 0.56 with no warning.
**Proof:** Review: test `{'f1': 0.5565, 'auc': 0.5}`, threshold source "optimized on training data".
**Fix plan:** Train always scores the dummy model in CV (shown in the race only if selected). Red warnings when the winner does not clearly beat the dummy in CV, when the AUC range includes 0.5, or when the model says "yes" to more than 95% of rows. The cut-off stays at 0.5 for a model that does not beat the dummy.
**Done when:** a pure-noise target gives the warning and keeps 0.5.
**Test:** `tests/test_pipeline.py::test_no_skill_model_is_flagged_and_keeps_half` (slow), `tests/test_checks_review.py::test_skill_warnings`

### ML-2 · High · Fixed
**Problem:** [#6] For 3+ classes F1 is weighted by class size, but the "balanced" goal says every answer counts and HELP Example 4 says the rare class counts too.
**Proof:** PyCaret metric container and `evaluate.py:42` use `average="weighted"`; a model that never predicts a 2% class gets weighted F1 0.97 vs macro F1 0.66.
**Fix plan:** Add a `Macro F1` CV metric (add_metric) and `f1_macro` test score; the balanced goal maps to Macro F1 for 3+ classes; leaderboard/results say which F1; fix HELP Example 4 and the goal text.
**Done when:** a never-predicted 2% class gives a low macro F1; balanced goal uses it.
**Test:** `tests/test_checks_review.py::test_macro_f1_punishes_missing_rare_class`, `::test_balanced_goal_uses_macro_f1_for_several_answers`, `tests/test_pipeline.py::test_multiclass_macro_f1_run` (slow)

### ML-3 · High · Fixed
**Problem:** [#8] The "beats 50% in 9 of 10 re-samples" rule re-samples the same out-of-fold rows that picked the cut-off, so it is optimistic.
**Proof:** Review simulation (weak model, MCC): passed in 173/300 cases, beat 0.5 on fresh data in only 78 of them (45%).
**Fix plan:** Cross-fitted check: the folds' out-of-fold predictions are split in halves; the cut-off is chosen on one half and its gain over 0.5 measured on the other, both ways, repeated over random half-splits; the cut-off moves only when it wins on held-out rows in ≥ 90% of repeats. Soften HELP 5.8 / UI wording.
**Done when:** simulation: no-skill target moves the cut-off in ≤ ~10% of seeds; clearly imbalanced learnable target still moves.
**Test:** `tests/test_checks_review.py::test_crossfit_cutoff_rarely_moves_on_noise`, `::test_crossfit_cutoff_moves_when_it_helps`, `::test_fast_grid_scores_equal_sklearn`. Evidence (60 seeds, no skill, MCC): old rule moved 39/60; new ≤ 6/60. Weak real skill: new rule moves less often (23/40 vs ~92%) but every move helped on fresh data.

### ML-4 · Medium · Fixed
**Problem:** [#11] 95% ranges are bootstrapped row by row, too narrow for group splits (correlated rows) and forecasts (correlated steps).
**Proof:** `bootstrap_ci` (`src/checks.py:443`), forecast use at `forecasting.py:469`.
**Fix plan:** `bootstrap_ci(..., groups=)` re-samples whole groups; evaluate passes the group column for group splits and the series for forecasts; the method is named in the summary and the results tooltip.
**Done when:** with strongly correlated rows per group, the group range is wider than the row range.
**Test:** `tests/test_checks_review.py::test_group_bootstrap_is_wider`, `tests/test_pipeline.py::test_group_split_keeps_group_out_of_features` (slow: method recorded)

### ML-5 · Medium · Fixed
**Problem:** [#12] The reported MASE pools one scale over all series; AutoGluon's MASE (used to pick the winner) scales each series by its own seasonal error, so the two numbers differ.
**Proof:** `forecasting.py:447-449`.
**Fix plan:** Per-series MASE (mean over series of MAE / that series' in-sample seasonal-naive error), same as AutoGluon; HELP 7.3 explains it.
**Done when:** matches a hand-computed example.
**Test:** `tests/test_forecast.py::test_mase_is_per_series`

### ML-7 · Low · Fixed
**Problem:** [ISSUES ML-11, ML-9] The UI does not say that reasons are approximate, or that a column can leak without being flagged.
**Proof:** Review section 6.
**Fix plan:** Notes in the explanations panel (unless SHAP was used) and the leak-check area, with a link to the HELP lesson.
**Done when:** both notes appear in the UI.
**Test:** `tests/test_ui_text.py::test_limit_notes_present`, `::test_csv_predict_reports_the_reason_method`; the browser tests (`tests/test_ui.py`) render both areas without JS errors

### Reliability and validation

### VAL-1 · High · Fixed
**Problem:** [#9] Settings pass validation and then fail with "No model could be trained. Check the log above." or a raw sklearn message: group split with fewer groups than folds, a one-class target, an all-empty target, unknown model ids (one wrong id next to good ones is skipped silently).
**Proof:** Review break-it runs.
**Fix plan:** Static model catalog per task in `src/model_catalog.py` (no PyCaret import) checked in `config_errors`; data checks (groups ≥ folds, ≥ 2 classes, non-empty target) in the API before the job starts and in ingest for the CLI; train's last-resort message names the cause.
**Done when:** each case is refused before training with a plain message.
**Test:** `tests/test_config.py::test_unknown_model_ids_refused`, `::test_no_model_trained_message_names_the_cause`, `::test_model_catalog_matches_pycaret` (slow), `tests/test_api.py::test_data_problems_caught_before_training`, `tests/test_checks_review.py::test_data_errors`

### VAL-2 · Low · Fixed
**Problem:** [#18] Wrong LightGBM / XGBoost / CatBoost settings (`num_leavs`) are silently ignored.
**Proof:** Review: `{"lightgbm": {"num_leavs": 3000}}` completed.
**Fix plan:** Check against the estimator's `get_params()` plus a documented alias list; unknown names stop with the valid list.
**Done when:** `num_leavs` stops the run with a plain message; aliases like `feature_fraction` work.
**Test:** `tests/test_config.py::test_lightgbm_typo_refused`

### VAL-3 · Low · Fixed
**Problem:** [#17] Defaults differ: `numeric_imputation` is median in the UI and mean in `params.yaml`; the `params.yaml` default `drop_columns: [customer_id]` leaks into API calls.
**Proof:** Review defaults diff.
**Fix plan:** `params.yaml` is the single source of defaults (`median`, `drop_columns: []`); `app/options.py` reads its defaults from it.
**Done when:** UI, params.yaml and API defaults are identical; no dataset-specific default.
**Test:** `tests/test_config.py::test_one_source_of_defaults`

### REL-1 · Medium · Fixed
**Problem:** [#15] The model server returns 500 on ~1% of requests right after a cold start, without a traceback.
**Proof:** Review: 3 cold bursts of 200 requests: 1, 0, 2 errors. Cause unverified (likely concurrent first loads outside the lock).
**Fix plan:** Reproduced (4 workers, 200 parallel cold requests: errors in 6 of 9 cold starts). Root cause from the logged traceback: PyCaret's `load_model` → `_get_deps_info` swaps `sys.stdout`/`sys.stderr` while importing, so overlapping loads in one process fail with `OSError: Bad file descriptor` (and the swap hid the tracebacks). Fix: one load at a time per process in `ModelCache.get` (each model loaded once), and `serving.log_unexpected` writes tracebacks to `sys.__stderr__` and `storage/logs/*.log`.
**Done when:** 200 parallel requests on a cold cache give 0 errors.
**Test:** `tests/test_serving.py::test_model_loads_never_overlap` (fast: 40 parallel loads before, 1 after), `::test_cold_cache_parallel_requests` (slow: real 4-worker server, 3 cold starts × 200 requests, 0 errors)

### REL-2 · Low · Open
**Problem:** [#20] CSV parsing during upload runs on the event loop and blocks the server.
**Proof:** Review: 150 MB upload stalled `/api/health` 0.65 s.
**Fix plan:** Parse and profile in a thread pool.
**Done when:** `/api/health` answers quickly during a big upload.
**Test:** `tests/test_api.py::test_health_responsive_during_upload`

### REL-3 · Low · Open
**Problem:** [#21] One drifting row marks every row of the batch as drifted in the monitoring log.
**Proof:** `serving.py` `log(..., drift_rows)`.
**Fix plan:** `drift_report` returns which rows are unusual; the log stores a flag per row.
**Done when:** a batch with one unusual row logs exactly one drift flag.
**Test:** `tests/test_checks_review.py::test_drift_rows_per_row`

### Privacy and docs

### PRIV-1 · Medium · Open
**Problem:** [#13] Forecast runs contact huggingface.co on every run, even when the weights are cached.
**Proof:** Review: 7 DNS lookups of huggingface.co per stage; works with the network blocked.
**Fix plan:** `scripts/download_models.py` is the explicit download step; stages set `HF_HUB_OFFLINE=1` when every needed model is cached, and print what will be downloaded otherwise. HELP 1 says exactly what is downloaded and when.
**Done when:** with cached weights, a forecast run makes 0 network calls.
**Test:** `tests/test_forecast.py::test_offline_when_weights_cached` (slow, needs the extra)

### DOC-1 · Low · Open
**Problem:** [#22] `examples/store_sales.yaml` (7 models, 90-minute limit) differs from the 5-model setup in "Our results".
**Proof:** Review.
**Fix plan:** Align the example with the published setup.
**Done when:** they match.
**Test:** `tests/test_docs.py::test_store_sales_example_matches_results`

### DOC-2 · Low · Open
**Problem:** [new] Fixes above (ML-2, ML-3, VAL-3, DATA-*) can change published numbers.
**Proof:** —
**Fix plan:** Re-run the benchmarks and every published number; update HELP/README; old vs new in CHANGELOG with the reason.
**Done when:** every published number is current.
**Test:** `tests/test_benchmarks.py` (bench)

---

## ML: can affect results

### ML-11 🟡 Per-row reasons are an approximation
`src/explain.py` swaps one column at a time for typical training values. Effects that only appear when two columns change together are split between them or missed, and strongly related columns can share or swap credit. Good enough to answer "why" for a person; not an audit tool.
- **Idea:** offer exact SHAP for tree models as an optional extra (`shap~=0.44`, the version PyCaret 3.3 expects).

### ML-12 🟡 Fairness report limits
Only reports per group on the test set (one column at a time, no combinations like "older women"); small test sets give few groups with enough rows. It describes gaps, it doesn't fix them (no re-weighting or per-group cut-offs).

### ML-13 🟡 Exam lock is per run, not enforced
`lock_test` is opt-in, and the CLI (`dvc metrics show`) always shows the test score. `exam_views` counts runs on the same uploaded file, not the same test rows (different `test_size`/`split` give different exam rows).

### ML-10 🟡 Drift check limits
The predict-time drift check (0.3.0) looks at one column at a time (range, unseen categories, empty share, median). It misses changes in how columns relate to each other and slow shifts inside the training range, and it can't tell whether a change matters to the model.

### ML-9 🟡 Leakage check limits
It scores one column at a time, so it misses leaks spread across two columns (e.g. `total - paid`), and leaks below the cut-off (default 0.98). Honest strong columns can reach ~0.95 (credit-card V14), so lowering the cut-off will cause false alarms.

---

## Engineering

### E-9 🟡 Job store is one SQLite file on one disk
Several workers / servers can share it only if they share the disk (`storage/`). Not a multi-machine cluster: for that, move job state to Postgres and runs to shared storage. A stage that is still running when the server restarts is adopted and continues; only when the stage process itself dies (machine reboot, kill) is the stage restarted from its beginning (no checkpoints inside a stage). Adoption needs the new server on the same machine.

### E-10 🟡 Accounts are basic
Users file + per-user tokens + 3 roles. No single sign-on, no password reset (an admin issues a new token), no teams or sharing of a single run with one other editor (viewers see everything; editors only their own). Tokens travel in a header or cookie: use HTTPS.

### E-11 🟡 Monitoring needs outcomes sent back
Live quality is only known for predictions whose real outcome comes back via `/feedback`. Predictions made through a run's own `/predict` or `/predict-rows` (not a model in use) are not logged. There are no alerts (e-mail / Slack): warnings show on the page and in `/monitor`.

### E-3 🟡 Slow on big data (mostly fixed)
- **Done:** quick look (`data.sample_rows`), `tune.time_limit`, warnings for slow models in the log, results and (0.5.0) in the form before starting.
- **Still open:** `compare.budget_time` is checked between models, so one slow model can still run long. The cut-off search re-trains the final model K more times (capped by `threshold.max_rows`).

### E-12 🟡 Browser tests cover the main path only
`tests/test_ui.py` drives a guided run, the forecast form, the join editor, the models-in-use page and the Help page in headless Chromium. Not covered: compare page interactions, prediction upload in the UI, the per-model settings editor, mobile layout. The JS files share one global scope: two files declaring the same top-level name break the page (see CLAUDE.md).

---

## Forecasting

### FC-1 🟡 Forecasting limits
- Covariates must be numbers; categorical covariates are not passed yet. Past-only covariates come only from joins that are not `known_in_advance` (ML-6); a past-only column of your main table can't be chosen yet.
- One horizon per model; no hierarchy (shop totals vs product level) or reconciliation.
- Neural models trained on your data (DeepAR, TFT, PatchTST, WaveNet) are slow on CPU; foundation models download 30 MB-1.3 GB once.
- Joins (`data.joins`) add columns but there are no **static** series features yet: store details like city or type are added as columns, which forecasts can only use if they are numbers (as covariates).
- The UI join editor has no "columns to bring" choice (YAML `columns:` only): every column of the other file is joined, and its text columns also appear in the "known in advance" picker, where they fail with an error if ticked.
- A file uploaded only to be joined is also offered as a main table in "or use an uploaded file".
- No fairness, drift or per-row reasons for forecasts; the exam is one window (the last `horizon` steps), so its score is noisy on few series.

---

## Technical risk

### T-1 🟠 Hard dependency on PyCaret 3.3
- Python ≤ 3.11 only; scikit-learn 1.4.2, numpy 1.26.4 and pandas 2.1.4 are pinned because newer versions break PyCaret.
- Four PyCaret bugs needed workarounds (see [ARCHIVE.md](ARCHIVE.md)); more will come.
- **0.5.0:** forecasting already runs on AutoGluon (no PyCaret), and the optional extras install next to the pins.
- **Long-term option:** move classification/regression to AutoGluon-Tabular or an own scikit-learn + Optuna pipeline. Not done: it replaces the engine under every feature built so far (P-1…P-4 workarounds, cut-off, tuning control, explanations). The tests (Kaggle score floors, UI test) are the safety net for that switch.

---

## Scope and strategy

### S-1 Positioning
"Data in, best model out" already exists (PyCaret, AutoGluon, H2O, FLAML, Vertex/SageMaker/Azure AutoML). What's distinctive here: plain-language explanations for non-technical users, reproducible runs, and fully local (data never leaves the machine; foundation models download their weights, they don't upload data). New work should strengthen those three.

### S-2 The hard part happens before the CSV
Defining the question (what counts as churn: 30 or 90 days?), joining tables, and building features are outside the pipeline. The project assumes one clean table with a target column.

### F-1 🟡 Data types not supported
Tabular classification, regression and time-series forecasting are supported. Not: images, clustering, anomaly detection, multiple tables. Free text only as word counts (`free_text: use`), no language models.
