# Revision experiments (IEEE Access, manuscript Access-2026-56051)

These files add the experiments requested in peer review to the repository. They sit next to the
original notebooks (1 to 3), which are unchanged.

## Notebooks

| File | What it does | Where to run |
|---|---|---|
| `notebooks/NLP_Notebook4_Revision_TFIDF.ipynb` | TF-IDF models (logistic regression, linear SVM, Naive Bayes, random forest, XGBoost): main cross-validation with per-text scores, threshold sensitivity, controlled leakage, Reddit-style removal with a random-removal control, form-only model, near-duplicate checks, keyword rules and external lexicon, cross-dataset tests with bootstrap-ready scores | CPU, about 25 minutes |
| `notebooks/NLP_Notebook5_Revision_DistilBERT.ipynb` | The same experiments for DistilBERT, plus 512-token and Reddit-title models | GPU (Colab T4), about 2.5 hours |

Notebook 4 needs **scikit-learn 1.6.1** (installed by its first cell). Newer versions give slightly
different random-forest results; 1.6.1 reproduces the published numbers exactly.

DistilBERT training on a GPU is not exactly reproducible, so a re-run of Notebook 5 can differ in the
third decimal place. The manuscript (Section IV-J) says which tables use which run.

## Data (not included)

Download both files from their original sources (the tweets from Kaggle, the Reddit posts from Mendeley Data; links in README.md) and put them next to the notebooks:

- Suicidal Tweet Detection Dataset: `Suicide_Ideation_Dataset(Twitter-based).csv`
- Suicidal Ideation Detection Reddit Dataset: `Suicidal_Ideation_Detection_Reddit_Dataset-Version_2.csv`

The repository holds no tweet or post texts. The data files are listed in `.gitignore`.

## Results

`results/results_revision_classical/` (Notebook 4) and `results/results_revision_bert/` (Notebook 5)
contain scores, labels and row numbers only. `results_revision_classical/run_log.txt` is the printed
output of the Notebook 4 run.

`results/label_audit/` holds the answers of the two annotators (row numbers and answers only) and
`label_audit.py`, which computes Cohen's kappa, the label-noise estimate and Table XV.

## Figures

`figures/fig2_leakage_f1.png` and `figures/fig3_cross_dataset_ap.png` are Figs. 2 and 3 of the
revised manuscript.
