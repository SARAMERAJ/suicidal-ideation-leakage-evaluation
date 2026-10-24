# How Much Suicidal-Ideation Detection Accuracy Survives Leakage-Free and Cross-Dataset Evaluation?

Code for the paper by **Sara Mohammed Meraj Zaki**.

Papers that use the public Kaggle *Suicidal Tweet Detection Dataset* (1,787 labelled tweets) often report accuracies above 95%. This repository re-runs that benchmark under stricter evaluation:

1. **Leakage.** Upsampling the minority class *before* the train/test split puts 69.9% of the suicidal test tweets into the training set and adds 0.04 to 0.11 to F1.
2. **Leakage-free comparison.** After removing duplicates and keeping all preprocessing inside the training folds (3 × 5-fold CV), the TF-IDF classifiers reach F1 0.86 to 0.87 and DistilBERT reaches 0.946.
3. **Dataset artefacts.** Labels follow keywords (90% to 100% of texts containing words such as "die" or "hate" are labelled suicidal), and a rule that flags any of 20 learned words reaches F1 0.82. The suicidal class also contains 93 long, lower-case, unpunctuated posts that read like forum posts; the other class has only one.
4. **Cross-dataset test.** Trained on the tweets and tested on 3,088 Reddit posts, the models reach F1 0.72 to 0.85, and only 0.39 to 0.68 on short Reddit titles.

## Main results

Leakage-free repeated cross-validation (15 test folds, mean):

| Model | F1 | Recall | PR-AUC | Suicidal tweets missed (of 643) |
| --- | --- | --- | --- | --- |
| DistilBERT | 0.946 | 0.955 | 0.986 | 25 |
| Random forest | 0.860 | 0.785 | 0.947 | 133 |
| Logistic regression | 0.871 | 0.877 | 0.944 | 76 |
| Linear SVM | 0.872 | 0.875 | 0.943 | 78 |
| Naive Bayes | 0.856 | 0.848 | 0.934 | 99 |
| XGBoost | 0.863 | 0.818 | 0.929 | 121 |
| *Keyword rule (any of top 20 words)* | *0.819* | *0.812* | – | – |

![Leaky vs leakage-free F1](figures/Fig2_leaky_vs_leakage_free_F1.png)

![Cross-dataset PR-AUC](figures/Fig3_cross_dataset_PR_AUC.png)

## Repository contents

| Path | What it is | Paper |
| --- | --- | --- |
| `NLP_PartB_LeakageFree.ipynb` | Replicates the leaky upsample-then-split pipeline, then runs leakage-free repeated 5-fold CV for logistic regression, linear SVM, Naive Bayes, random forest, XGBoost and DistilBERT; statistical tests, ablations, top terms, error analysis | Tables I–V, XI; Figs. 1–2 |
| `NLP_Notebook2_CrossDataset.ipynb` | Trains on tweets and tests on Reddit (full posts and titles), and the reverse | Tables IX–X; Fig. 3 |
| `NLP_Notebook3_DatasetArtefacts.ipynb` | Non-tweet posts, cue-word label shares, keyword-rule baseline, all models without Reddit-style posts | Tables VI–VIII |
| `figures/` | Paper figures in PNG format for viewing. TIFF versions are retained separately for journal submission. | Figs. 1–3 |
| `results/` | Output tables written by the notebooks | – |
| `requirements.txt` | Python packages | – |

The notebooks are saved with their outputs, so every number in the paper can be checked without re-running them.

## Data (not included)

Neither dataset is redistributed here. Download them from the original sources and save them with these exact file names:

- **Suicidal Tweet Detection Dataset**, Kaggle: https://www.kaggle.com/datasets/aunanya875/suicidal-tweet-detection-dataset
  Save as `Suicide_Ideation_Dataset(Twitter-based).csv`.
- **Suicidal Ideation Detection Reddit Dataset, Version 2** (Mafi & Alam, 2023), Mendeley Data: https://doi.org/10.17632/z8s6w86tr3.2
  Save as `Suicidal_Ideation_Detection_Reddit_Dataset-Version_2.csv`.

## How to run

**Google Colab (recommended, used for the paper)**

1. Open a notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Upload the dataset file(s) with the Files panel. NLP_PartB_LeakageFree.ipynb and NLP_Notebook3_DatasetArtefacts.ipynb need the tweet file; NLP_Notebook2_CrossDataset.ipynb needs both datasets.
3. Run all cells. Results are saved to a `results_*` folder and downloaded as a zip.

**Locally**

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
jupyter notebook
```

Skip the last cell of each notebook (Colab download). DistilBERT needs a GPU to finish in reasonable time; set `RUN_BERT = False` to run only the classical models.

On a Colab T4 each notebook finishes in roughly 15 to 30 minutes.

## Reproducibility

- All random seeds are fixed at 42. Every model is scored on the same 15 outer folds.
- TF-IDF fitting, chi-square selection and hyperparameter search (inner 3-fold CV on PR-AUC) all happen inside each training fold.
- DistilBERT results can vary slightly between GPU runs.

## Ethics

Both datasets are public and de-identified. This repository contains no tweets or posts. The notebooks write two files that do contain texts, `PRIVATE_errors_for_manual_review.csv` and `PRIVATE_label_audit_sample.csv`; `.gitignore` excludes them, and they must not be shared.

The models here are research artefacts. Do not use them to screen real people.

If you or someone you know is struggling, please contact a local crisis line or emergency services.

## Citation

If you use this code, please cite the paper (details will be added on publication):

```
S. M. M. Zaki, "How Much Suicidal-Ideation Detection Accuracy Survives Leakage-Free and
Cross-Dataset Evaluation? Evidence from a Public Twitter Benchmark," under review, 2026.
```

## License

Code is released under the MIT License (see `LICENSE`). The datasets keep their original licences.
