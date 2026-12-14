# Project review (December 2026)

An honest review of the project's weak points: the idea, the ML, the engineering and the UX. Most points came up while testing on Titanic, Telco churn and credit-card fraud.

- **Status table below:** what has been fixed since (see [CHANGELOG.md](CHANGELOG.md), v0.2.0 to v0.5.0).
- **Original review:** kept word for word at the bottom (Hinglish), so the reasoning isn't lost.
- **Open items:** tracked in [ISSUES.md](ISSUES.md).

## Status of every point (updated 2026-12-12)

| Ref | Point | Status | Where |
|---|---|---|---|
| A1 | Crowded market, focus on: explanations, DVC reproducibility, local data | Strategy, no code | [ISSUES.md](ISSUES.md) S-1 |
| A2 | Hard work (problem framing, joins, features) is outside the pipeline | Partly: leakage check, data report, and **joins** of other files by key (`data.joins`, after v0.5.0); problem framing and feature building stay with the user | ISSUES S-2 |
| A3 | Non-technical user + wrong model + full confidence | ✅ **Fixed** (0.2–0.4): leakage warning, honest cut-off, confidence ranges, drift warnings, fairness report, per-row reasons, data report | ISSUES ML-10, ML-12 (limits) |
| A4 | Scope: only tabular classification/regression | Partly (0.5.0): **time-series forecasting** added (30 models incl. TimesFM 3, Chronos, Toto); images / clustering / multiple tables still out | ISSUES F-1, FC-1 |
| A5 | PyCaret dependency risk (Python ≤3.11, old pins, 4 bugs) | Open by choice: bugs worked around and covered by tests; forecasting already runs without PyCaret (AutoGluon) | ISSUES T-1 |
| B1 | Always random split | ✅ **Fixed**: `data.split: group / time`, with group/time-aware CV folds | `src/checks.py` `split_data`, `src/train.py` |
| B2 | No leakage check | ✅ **Fixed**: per-column stand-alone score, `warn` / `drop`, shown in UI before training | `leakage_report`, `/api/datasets/{id}/checks` |
| B3 | Fixed 50% cut-off | ✅ **Fixed**: cut-off optimized on out-of-fold training predictions (never test) | `best_threshold`, `threshold:` in params |
| B4 | Test set looked at again and again | ✅ **Fixed** (0.4.0): runs ranked by CV score everywhere, optional exam lock, reminder after 3+ exam looks | ISSUES ML-13 (limits) |
| B5 | No confidence range on scores | ✅ **Fixed**: 95% bootstrap range for every test score | `bootstrap_ci`, `summary.json` `test_ci` |
| B6 | Only the winner is tuned (20 tries) | ✅ **Fixed** (0.3.0): `tune.top_n`, `tune.time_limit`; best after tuning wins | `src/train.py` |
| B7 | No column check at predict time | ✅ **Fixed**: missing / wrong-type columns stop with a clear error | `check_columns`, `models/schema.json` |
| B8 | No per-row "why?" (SHAP) | ✅ **Fixed** (0.4.0 / 0.5.0): top 3 reasons per row; exact SHAP for tree models (optional extra) | `src/explain.py` |
| B9 | No bias / fairness check | ✅ **Fixed** (0.4.0): `data.sensitive_columns` → exam scores per group with warnings | `checks.group_report` |
| B10 | Free text treated as a category | ✅ **Fixed** (0.3.0): detected; drop / word counts (TF-IDF) / keep | `checks.find_free_text` |
| C | No login | ✅ **Fixed (basic)**: optional shared token `AUTOML_API_TOKEN` | `app/main.py` |
| C | CORS `*` | ✅ **Fixed**: closed by default, `AUTOML_CORS_ORIGINS` to open | `app/main.py` |
| C | No upload size limit, whole file in memory | ✅ **Fixed**: streamed to disk, `AUTOML_MAX_UPLOAD_MB` (default 200) | `save_upload` |
| C | Jobs in a thread, JSON state, breaks with multiple workers | ✅ **Fixed** (0.5.0): SQLite job store, shared queue for several workers, resume after restarts | `app/jobstore.py` |
| C | No storage cleanup | ✅ **Fixed**: `scripts/cleanup_storage.py`, `AUTOML_KEEP_DAYS`, `/api/storage/cleanup` | `src/storage_cleanup.py` |
| C | No automated tests | ✅ **Fixed**: 35 tests (unit, API, end-to-end, Kaggle score floors) | `tests/` |
| C | Slow on big data (SMOTE/KNN/SVM, no sampling, no tuning time limit) | ✅ **Mostly fixed** (0.3–0.5): quick look on a sample, tuning time limit, slow-model warnings before training | ISSUES E-3 |
| C | UI runs outside DVC | ✅ **Fixed** (0.5.0): run manifest, Reproduce (scores match exactly), optional MLflow | `utils.write_manifest` |
| C | Real-time single-row predict API | ✅ **Fixed**: `POST /api/jobs/{id}/predict-rows`, model kept in memory | `app/main.py` |
| C | Model registry, monitoring | ✅ **Fixed** (0.5.0): models in use (versions, roll-back), prediction log, feedback, live monitoring; separate model server | `app/serving.py` |
| C | 900-line single JS file | ✅ **Fixed** (0.5.0): 8 small files under `app/static/js/`, headless-browser tests | `tests/test_ui.py` |
| D | No run-compare screen | ✅ **Fixed**: "Compare runs" page + `/api/compare` | `static/js/compare.js` `renderCompare` |
| D | Metric choice too technical | ✅ **Fixed** (0.4.0): "What matters most?" sets the score and the cut-off together | `options.GOALS` |
| D | No data-quality report | ✅ **Fixed** (0.4.0): duplicates, empty/constant columns, outliers, related columns, answer balance | `checks.data_quality` |
| D | 40+ options, needs a wizard | ✅ **Fixed** (0.5.0): guided step-by-step mode (default) + beginner's guide (Help page) | `static/js/form.js`, `docs/HELP.md` |
| D | Target guessed from the last column | ✅ **Fixed**: guessed from the name (churn, label, price…), else last non-ID column | `guess_target` |
| E1–E5 | "Fix first" list (cut-off, leakage, group/time split, predict check, tests) | ✅ **All five done** | — |

Benchmarks after the fixes (quick settings, no tuning; `tests/test_benchmarks.py`):

| Dataset | Models | AUC | F1 | Cut-off chosen |
|---|---|---|---|---|
| Titanic | lr, rf | 0.83 | 0.74 | 0.33 |
| Telco churn | lr, rf | 0.84 | 0.61 | 0.33 |
| Credit-card fraud | lr only | 0.96 | 0.78 (precision 83%, recall 73%) | 0.11 |

---

## Original review (verbatim)

Seedhi aur imaandaar baat. Kuch cheezein idea ke level pe hain, aur kuch is project ke code mein. Ye list maine sirf andaze se nahi banayi; zyaadatar baatein testing ke dauraan saamne aayi hain.

---

### A. Idea ke level pe problems

**1. Ye bazaar pehle se bhara hua hai.**
"Data do, best model lo" ko AutoML kehte hain, aur ye bahut saare tools pehle se karte hain: PyCaret khud, AutoGluon, H2O, FLAML, aur cloud mein Google Vertex AutoML, AWS SageMaker Autopilot, Azure AutoML. Isliye "end-to-end model banata hai" akele koi USP nahi hai. Is project ki asli khaasiyat ye hai:
- non-technical user ke liye simple explanations
- DVC se har run reproducible
- apne computer pe chalta hai, data bahar nahi jaata

Agar isse aage le jaana hai, to inhi teen cheezon pe focus karna hoga.

**2. Mushkil kaam pipeline ke bahar hi reh jaata hai.**
ML mein asli mehnat model chunne mein nahi hoti. Wo in sawalon mein hoti hai:
- Sahi sawaal kya hai? (Churn ki definition kya hai: 30 din ya 90 din?)
- Sahi data kahan se aaye? Aksar kai tables jodne padte hain.
- Leakage: kahin koi column jawab chupke se bata to nahi raha?
- Achhe features banana

Ye project maan ke chalta hai ki aapke paas ek saaf CSV hai jisme ek target column hai. Real duniya mein wahan tak pahunchna hi 70–80% kaam hai. Ye sirf mera andaza nahi, ML mein ye kaafi common anubhav hai.

**3. Non-technical user ke haath mein galat model, poore confidence ke saath.**
Aapka credit card run iska example hai: accuracy 97% dikh rahi thi, par model ke 100 alarms mein se 93 galat the. Maine warnings jodi hain, par system ye nahi pakad sakta ki:
- data ka sawaal hi galat hai
- training data purana hai aur ab ki duniya badal chuki hai
- model kisi group ke saath galat bartav kar raha hai

Jitna aasaan tool hoga, galat model deploy hone ka khatra utna hi badhega.

**4. Scope chhota hai.**
Abhi sirf table wala data, aur usme sirf classification aur regression. Ye cheezein nahi hain:
- time series forecasting (sales, demand)
- text, images
- clustering (customer segments)
- multiple tables

**5. PyCaret pe poori nirbharta sabse bada technical risk hai.**
- Python 3.12+ support nahi hai. Ek article ke hisaab se PyCaret Python 3.9-3.11 support karta hai.
- Aakhri bada update scikit-learn 1.4 aur pandas 2.0 ka support laaya tha. Usi ke wajah se aapko purane versions pin karne pade: scikit-learn 1.4.2, numpy 1.26.
- Testing mein PyCaret ke andar **4 bugs** mile jinke workaround mujhe likhne pade:
  - text labels pe F1 galat calculate hota tha
  - polynomial features + feature selection pe crash
  - polynomial features + outlier removal pe crash
  - badi values pe yeo-johnson transform crash

Aage bhi aise bugs aayenge, aur naye Python ya libraries pe upgrade karna mushkil hota jaayega.

---

### B. ML ke level pe kamiyan: sabse important, kyunki ye results galat kar sakti hain

| # | Kami | Kya galat ho sakta hai | Kitni serious |
|---|---|---|---|
| 1 | **Data hamesha random split hota hai** | Agar ek customer ki kai rows hain, to wahi customer train aur test dono mein aa sakta hai. Agar data time ke hisaab se hai (sales, fraud), to model future se seekh ke past pe test hota hai. Dono cases mein **score asli se zyaada dikhta hai**. | 🔴 High |
| 2 | **Leakage ka koi check nahi** | Koi column agar akela hi jawab bata de (jaise "refund_amount" fraud predict karte waqt), to 99% score aayega aur asli duniya mein model fail ho jaayega. | 🔴 High |
| 3 | **Yes/no ka cut-off fixed 50% hai** | Imbalanced data mein ye galat hai. Credit card case mein threshold badal ke precision aur recall ka balance kaafi sudhar sakta tha. Abhi ye option hi nahi hai. | 🔴 High |
| 4 | **Test data baar-baar dekha jaata hai** | Aap 10 runs karke jiska test score best ho wo chunte ho, to test data bhi chupke se "training" ban jaata hai. Score phir optimistic ho jaata hai. | 🟠 Medium |
| 5 | **Score pe confidence range nahi** | Titanic ke test mein sirf 179 rows hain. 0.77 aur 0.80 ka fark shayad sirf luck ho. UI ye nahi batata. | 🟠 Medium |
| 6 | **Sirf winner tune hota hai** | Tuning se pehle 2nd number wala model tuning ke baad jeet sakta tha (Titanic mein LightGBM aur RF mein 0.0001 ka fark tha). Tuning bhi sirf 20 tries ki hai. | 🟡 Low |
| 7 | **Predict pe column check nahi** | Naye data mein koi column missing ho ya uska type badal gaya ho, to pipeline chupchaap galat predictions de sakti hai. Maine iska test nahi kiya hai, isliye pakka nahi keh sakta. | 🟠 Medium |
| 8 | **"Kyun?" ka jawab nahi** | Sirf overall feature importance hai. Non-technical user ko chahiye: "is customer ko churn kyun bola?" Iske liye per-row explanation (SHAP) chahiye. | 🟠 Medium |
| 9 | **Bias/fairness check nahi** | Titanic aur Telco mein gender jaise columns hain. Model unke basis pe bhed-bhaav kar raha hai ya nahi, koi check nahi. | 🟠 Medium |
| 10 | **Free text handle nahi hota** | "Customer complaint" jaisa text column category ki tarah treat hota hai, jo bekaar hai. | 🟡 Low |

---

### C. Engineering ke level pe kamiyan

**Security (agar office network pe chalaya, to ye pehle theek karna):**
- Koi login nahi. Jiske paas URL hai, wo kisi ka bhi data aur model dekh, download aur delete kar sakta hai.
- CORS sabke liye khula hai (`*`).
- Upload ki koi size limit nahi. Poori file memory mein padhi jaati hai, to 1–2 GB ki file server gira sakti hai.

**Job system kamzor hai:**
- Jobs server ke andar hi ek thread mein chalti hain. Server restart hua to chalti hui training kho jaati hai.
- State JSON files mein hai. Agar uvicorn ko multiple workers ke saath chalaya, to system toot jaayega.
- Production ke liye ek asli queue (Celery/RQ + Redis) aur database (SQLite/Postgres) chahiye.

**Storage cleanup nahi:** har run ka data, model aur charts hamesha ke liye `storage/` mein padha rehta hai. Delete sirf haath se hota hai.

**Koi automated tests nahi:** is conversation mein maine **7 bugs** manual testing se pakde: 4 PyCaret workarounds aur 3 mere apne code ke (duplicate rows, "each class" label, verdict line). Tests ke bina har naya feature kuch purana tod sakta hai, aur pata bhi nahi chalega.

**Speed:**
- Bade data (2.8 lakh rows) pe SMOTE, KNN aur SVM bahut slow hain.
- Pehle sample pe jaldi andaza lene ka option nahi hai.
- Tuning ka koi time limit nahi hai.
- Mere test environment mein LightGBM kaafi slow tha. Mac pe behtar hoga, par bade data pe ye dikkat aayegi.

**Do alag duniya:** CLI wale runs DVC mein version hote hain, par UI wale runs `storage/` mein jaate hain aur DVC se bahar rehte hain. "Har run reproducible" ka promise sirf aadhe system pe lagu hota hai.

**Deployment adhura hai:**
- Model sirf `.pkl` download aur CSV upload karke batch prediction tak hai.
- Ek row ke liye real-time prediction API nahi hai.
- Model registry nahi hai (kaunsa model "production" mein hai).
- Monitoring nahi hai (model ki performance time ke saath gir to nahi rahi).

**Frontend:** 900 lines ka ek hi JavaScript file. Prototype ke liye theek hai, par aage badhane pe sambhaalna mushkil hoga.

---

### D. UX ki kamiyan

- **Runs ko compare karne ka screen nahi.** Aapne khud credit card ke do runs ko text copy karke compare kiya. Ye UI mein ek side-by-side table hona chahiye.
- **Metric chunna abhi bhi technical hai.** Behtar ye hoga ki UI simple sawaal pooche: "Fraud miss hona zyaada bura hai ya galat alarm?" aur jawab se metric aur threshold khud set kare.
- **Data quality report nahi.** Upload ke baad ye dikhna chahiye: correlations, suspicious columns (leakage), class balance ka chart, outliers.
- **40+ options.** Presets madad karte hain, par non-technical user ke liye ek step-by-step wizard behtar hoga.
- **Target ka andaza aakhri column se lagaya jaata hai.** Kai files mein ye galat hoga.

---

### E. Kya pehle theek karna chahiye (priority order)

**🔴 Pehle: ye results ko galat bana sakte hain**
1. **Threshold tuning:** imbalanced data ke liye best cut-off khud dhoondhna.
2. **Leakage detector:** jo column akela hi target ko 95%+ bata de, use flag karna.
3. **Group split aur time split:** "customer_id ke hisaab se split karo" aur "date ke hisaab se purana train, naya test" ke options.
4. **Predict pe column check:** missing ya extra columns pe saaf error.
5. **Automated tests:** kam se kam teeno Kaggle datasets ke expected results pe ek test, taaki har update ke baad numbers check ho jaayein.

**🟠 Phir: ye ise sach mein useful banayenge**
6. Runs compare karne ka screen
7. Per-prediction explanation (SHAP): "ye prediction kyun"
8. Score pe confidence range, aur runs ko test ki jagah CV score se rank karna
9. Login, upload size limit, aur storage cleanup
10. Ek row ke liye real-time predict API

**🟡 Baad mein: bade faisle**
11. PyCaret ki jagah apna scikit-learn + Optuna pipeline, ya AutoGluon. Isse naye Python versions aur kam bugs milenge, par ye bada kaam hai.
12. Asli job queue + database
13. Time series aur text support
14. UI runs ko bhi DVC/MLflow mein track karna

---

**Seedha nichod:** learning ke liye aur ek saaf, ek-table wale problem pe jaldi baseline model banane ke liye ye project achha hai. Lekin isse bane model ko bina kisi samajhdar insaan ke check kiye production mein lagana abhi theek nahi hai, khaas kar tab jab data mein time, groups, ya rare classes hon. 🔴 wale 5 points theek ho jaayein, to ye kaafi bharose layak ban jaayega.
