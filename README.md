# Smart Quality Assurance Automation & Academic Advising System

Streamlit web app for a college Quality Assurance Unit:

1. **Quality Archive** – store, full-text search (TF-IDF), view and upload documents (PDF/DOCX/TXT); role-based
   confidentiality; compliance matrix showing missing required documents per course and term.
2. **Analytics Dashboard** – student performance, course difficulty, student surveys, instructors, cohort outcomes,
   automatic quality alerts.
3. **Performance Patterns (data mining)** – student clusters (k-means), prerequisite grade carry-over, risky
   co-enrolments (association rules with lift and significance), course-order effects (adjusted t-tests with
   Benjamini–Hochberg correction), frequent course sets and sequences.
4. **Academic Advisor** – reads the bylaws (prerequisites, credit-load limits, repeat rule, elective cap), predicts
   the grade each student is likely to earn in every eligible course (gradient boosting, validated on the last two
   terms), and picks the course set that maximises projected cumulative GPA for the chosen credit hours
   (exact knapsack + Dinkelbach), with a 90% range, scenarios, and warnings for risky course combinations.
5. **Degree planner** – a term-by-term roadmap to graduation (three strategies) that updates GPA, load limits and
   prerequisites after every planned term (optional summer terms, lecture-clash-free section choice via integer programming); **Advisor Backtest** – walk-forward validation against real past terms.

6. **Archive intelligence** – hybrid keyword + semantic (LSA) search, auto-detected metadata on upload, a plain-language
   assistant ("high failure rate and no improvement plan"), and an audit log of every search/view/download/upload.
7. **More mining** – early-warning model (first 1-3 terms, cross-validated), survey-comment sentiment/themes/topics, and a
   test of whether documented improvement plans are followed by better ratings or fewer failures.
8. **QA Report** – one-click PDF for the quality committee.

## Run

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

The first start generates the synthetic dataset in `data/synthetic/` (about 10 seconds).

## Data

Everything is read from a folder (default `data/synthetic`):

| File | Required columns |
|---|---|
| `bylaws.json` | grading scale, credit-load rules, graduation rules, repeat rule, course catalogue with prerequisites |
| `students.csv` | `student_id`, `cohort_year` (optional `entry_term`, `high_school_score`, `status`) |
| `enrollments.csv` | `student_id`, `course_id`, `term` (`Fall 2024`), `grade` (letter); optional `instructor_id` |
| `surveys.csv` | `course_id`, `term`, `q_overall`; optional `q_teaching`, `q_materials`, `q_assessment`, `q_workload`, `instructor_id` |
| `timetable.csv` (optional) | `course_id`, `season` (Fall/Spring/Summer), `days` (e.g. `Sun/Tue`), `start`, `end` (optional `section`) |
| `surveys.csv` comments | optional `comment` column enables the comment analysis |
| `documents.csv` + `documents/` | `doc_id`, `title`, `doc_type`; optional course, term, year, department, confidentiality, author, filename, tags |

**Switching to real, anonymized data needs no code change:** open *Data & Settings* (or edit `config.json`, or set the
`QA_DATA_DIR` environment variable), point `data_dir` at the real folder, optionally turn on ID hashing and fill
`column_map` if the column names differ, then validate and apply.

The synthetic data (540 students, 6 cohorts, ~14k enrollments, ~8k survey rows, ~750 documents) simulates a
credit-hour bylaws structure with discoverable effects: hard courses, prerequisite carry-over, overload penalties,
risky co-enrolments, helpful course orders, weak instructors and incomplete archives. No real person or record is used.

## Layout

```
app.py                 Streamlit interface
qa_system/
  bylaws.py            bylaws model (grading, load rules, prerequisites)
  synth.py             synthetic data generator
  data_loader.py       loading, validation, column mapping, anonymisation
  analytics.py         GPA rules and descriptive analytics
  patterns.py          data-mining of performance and sequences
  advisor.py           grade model + bylaw-constrained GPA optimiser
  archive.py           SQLite archive, search, compliance
```

Note: predictions and recommendations are decision support for a human advisor, not guarantees.

## Data pipeline (raw -> clean -> prepared -> modelled)

The synthetic export is **deliberately dirty** (`qa_system/dirt.py`): missing scores/instructors/ratings, duplicate rows, the same
status or term written in several ways, impossible values (score 999, rating 7). `qa_system/cleaning.py` repairs it at load time
(duplicates dropped, labels standardised, impossible values -> missing -> imputed with the median of the most specific group) and
logs every action; the raw tables stay available. The **Data Pipeline** page shows each stage with visuals before and after:
raw quality report and charts, cleaning log, exploration, feature engineering / scaling (Standard, MinMax, Robust) / one-hot
encoding / feature relevance, and the modelling choices. Algorithms: mining (k-means, association rules, Apriori, order effects),
ML (gradient boosting, logistic regression), **deep learning** (MLP neural network, compared with logistic regression and
gradient boosting in the early-warning model and available in the Data Lab), and optimisation (knapsack / MILP).

## Data Lab (general analysis workbench)

Page **Data Lab** works with *any* CSV/Excel table: no column name is hard-coded. Tabs follow the course requirements:

| Tab | What it does |
|---|---|
| Dashboard | rows/columns, types, missing, duplicates, data-quality score (0-100), automatic insights |
| Data explorer | first/last records, dtypes, descriptive statistics, categorical summary |
| Data cleaning | automatic quality report; recommended recipe with a justification per step; manual steps (duplicates, drop, impute mean/median/mode/constant/ffill/interpolate, type conversion, IQR/z-score outliers, text standardisation, replace); step log with before/after counts; recipe saved as JSON and replayable on another file |
| EDA | univariate (+normality, Q-Q), bivariate with the right test chosen automatically (Pearson/Spearman, Welch t, ANOVA, chi-square, effect sizes), correlation (3 methods), group-by, PCA / pair plot |
| Visualization | histogram, bar, pie, box, violin, scatter (+trend), line, heatmap, count plot; column filters; HTML download |
| Preprocessing | target and problem type, scaling (Standard/MinMax/Robust), one-hot or ordinal encoding, imputation, log / product / square features, K-best selection, class imbalance handling; all fitted on train only |
| Machine learning | Logistic/Linear, Polynomial, Decision Tree, KNN, SVM, Naive Bayes, Random Forest, Bagging, AdaBoost, Gradient Boosting, Voting, Stacking; hold-out + k-fold CV; accuracy/precision/recall/F1/AUC/confusion matrix/ROC or MAE/MSE/RMSE/R2; "did ensembling help?" verdict; permutation importance; grid-search tuning |
| Predict | single-row form, batch prediction on a new file, save the model (.joblib) |
| Clustering | K-Means, Hierarchical, DBSCAN; silhouette, Davies-Bouldin, elbow, PCA view, profiles |
| Export | cleaned CSV/Excel, analysis workbook, model results CSV, recipe JSON, PDF analysis report |

Built-in examples: a deliberately messy churn table, Wine, Breast cancer, Iris, Diabetes, and the QA system's own student table.
`tests/lab_newdata.py` runs the Data Lab on tables not used during development (house prices in Excel with text currency and
dd/mm/yyyy dates, an all-categorical survey in a cp1256 semicolon CSV, a wide multiclass table, and broken files).
`tests/lab_apptest.py` clicks through the whole workflow headlessly.

Reproducibility: random seed 42 everywhere; preprocessing lives inside the scikit-learn pipeline, so test data never leaks into
scaling, imputation, encoding or feature selection.

## Deployment

**Sign-in.** Create accounts (password hashes only, never plain text):

```powershell
python -m qa_system.auth add amal qa          # writes users.json (git-ignored)
python -m qa_system.auth hash amal qa         # prints a block for Streamlit Cloud secrets
```

Roles: `qa` (QA Officer: everything incl. audit log, reports, data settings), `advisor` (Public + Internal documents),
`faculty` (Public documents). With no users configured the app runs in open demo mode; set `QA_REQUIRE_LOGIN=1` to refuse
to start without accounts. Five wrong passwords lock an account for 5 minutes; sessions expire after 8 hours.

**Streamlit Community Cloud (demo for judges, synthetic data only).**
1. Push this folder to a GitHub repository (the synthetic data is generated on first start, about 10 seconds).
2. share.streamlit.io -> *Create app* -> pick the repo, branch `main`, main file `app.py`, Python 3.11.
3. *Advanced settings -> Secrets*: paste the output of `python -m qa_system.auth hash ...` (see `.streamlit/secrets.toml.example`).
4. Storage on Community Cloud is temporary: uploaded documents and the audit log reset when the app restarts.
   Never put real student data there.

**Docker (college server, real data).**

```powershell
docker build -t qa-advising .
docker run -d -p 8501:8501 -v qa_data:/data qa-advising
```

Put `users.json` and the real dataset folder (`dataset/`, same format) inside the `qa_data` volume; documents, the audit
log and uploads persist there. Put it behind HTTPS (reverse proxy) before exposing it outside the college network.
