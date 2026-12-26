# How Much Suicidal-Ideation Detection Accuracy Survives Leakage-Free and Cross-Dataset Evaluation? A Case Study of One Public Twitter Benchmark

Code for the paper by **Sara Mohammed Meraj Zaki** (IEEE Access, under review; revised December 2026).

The public Kaggle *Suicidal Tweet Detection Dataset* (1,787 labelled tweets) is used in several publications, some reporting accuracies above 95%. This repository re-runs that benchmark under stricter evaluation. The results describe this one benchmark; they are not a claim about suicidal-ideation detection in general.

1. **Leakage.** Upsampling the minority class *before* the train/test split puts about 70% of the suicidal test texts into the training set. In a controlled test, with folds, test texts and model settings held fixed, leaking 70% of the suicidal test texts into training adds 0.034 to 0.097 to F1 for the TF-IDF classifiers and 0.016 for DistilBERT.
2. **Leakage-free comparison.** After removing duplicates and keeping all preprocessing inside the training folds (3 × 5-fold CV), the TF-IDF classifiers reach F1 0.86 to 0.87 and DistilBERT reaches 0.946.
3. **Dataset properties.** Labels follow keywords (90% to 100% of texts containing words such as "die" or "hate" are labelled suicidal), and a rule that flags any of 20 learned words reaches F1 0.82. The suicidal class also contains 93 long, lower-case, unpunctuated texts that are unlikely to be ordinary tweets; the other class has only one. Removing them from training changes scores no more than removing the same number of random texts.
4. **Label audit.** Two independent annotators labelled 150 random tweets (Cohen's kappa 0.90). Both judged 56% of the tweets labelled suicidal to express no suicidal ideation, and none of the tweets labelled not suicidal to express it.
5. **Cross-dataset test.** Trained on the tweets and tested on 3,088 Reddit posts, the models reach F1 0.72 to 0.85, and only 0.39 to 0.68 on short Reddit titles, which models trained on Reddit titles classify with F1 0.79 to 0.92.

## Main results

Leakage-free repeated cross-validation (15 test folds, mean). AP = average precision (`average_precision_score`).

| Model | F1 | Recall | AP | Suicidal tweets missed (of 643, first repeat) |
| --- | --- | --- | --- | --- |
| DistilBERT | 0.946 | 0.955 | 0.986 | 25 |
| Random forest | 0.860 | 0.785 | 0.947 | 133 |
| Logistic regression | 0.871 | 0.877 | 0.944 | 76 |
| Linear SVM | 0.872 | 0.875 | 0.943 | 78 |
| Naive Bayes | 0.856 | 0.848 | 0.934 | 99 |
| XGBoost | 0.863 | 0.818 | 0.929 | 121 |
| *Keyword rule (any of top 20 words)* | *0.819* | *0.812* | – | – |

![Leaky vs leakage-free F1](figures/fig2_leakage_f1.png)

![Cross-dataset average precision](figures/fig3_cross_dataset_ap.png)

## Repository contents

| Path | What it is |
| --- | --- |
| `NLP_PartB_LeakageFree.ipynb` | Replicates the leaky upsample-then-split pipeline, then runs leakage-free repeated 5-fold CV for logistic regression, linear SVM, Naive Bayes, random forest, XGBoost and DistilBERT; ablations, top terms, error analysis |
| `NLP_Notebook2_CrossDataset.ipynb` | Trains on tweets and tests on Reddit (full posts and titles), and the reverse |
| `NLP_Notebook3_DatasetArtefacts.ipynb` | Reddit-style texts, cue-word label shares, keyword-rule baseline |
| `notebooks/NLP_Notebook4_Revision_TFIDF.ipynb` | Revision experiments for the TF-IDF models: controlled leakage, threshold sensitivity, Reddit-style removal with a matched random-removal control, near-duplicate checks, external lexicon, cross-dataset scores for bootstrap intervals, corrected resampled t-tests |
| `notebooks/NLP_Notebook5_Revision_DistilBERT.ipynb` | The same revision experiments for DistilBERT, plus 512-token and Reddit-title models |
| `figures/` | Paper figures (PNG) |
| `results/` | Output files written by the notebooks (scores and labels only) |
| `results/label_audit/` | Anonymised answers of the two annotators (row numbers and answers, no texts) and the script that computes the agreement and Table XV |
| `README_REVISION.md` | Details of the revision notebooks and results |
| `requirements.txt` | Python packages |

The notebooks are saved with their outputs, so the numbers in the paper can be checked without re-running them.

## Data (not included)

Neither dataset is redistributed here. Download them from the original sources and save them with these exact file names:

- **Suicidal Tweet Detection Dataset**, Kaggle: https://www.kaggle.com/datasets/aunanya875/suicidal-tweet-detection-dataset
  Accessed 11 October 2026. A Kaggle account may be needed to download it. Save as `Suicide_Ideation_Dataset(Twitter-based).csv`.
  Check: 1,787 rows, 660 "Potential Suicide post" and 1,127 "Not Suicide post".
- **Suicidal Ideation Detection Reddit Dataset, Version 2** (Mafi & Alam, 2023), Mendeley Data: https://doi.org/10.17632/z8s6w86tr3.2
  Published 17 November 2023, licence CC BY 4.0. Save as `Suicidal_Ideation_Detection_Reddit_Dataset-Version_2.csv`.
  Check: 15,477 rows.

## How to run

**Google Colab (recommended, used for the paper)**

1. Open a notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Upload the dataset file(s) with the Files panel. NLP_PartB_LeakageFree.ipynb and NLP_Notebook3_DatasetArtefacts.ipynb need the tweet file; the other notebooks need both datasets.
3. Run all cells. Results are saved to a `results_*` folder and downloaded as a zip.

**Locally**

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
jupyter notebook
```

Skip the last cell of each notebook (Colab download). DistilBERT needs a GPU to finish in reasonable time; set `RUN_BERT = False` to run only the classical models. Notebook 4 runs on a CPU in about 25 minutes; Notebook 5 needs a GPU (about 2.5 hours on a T4).

## Reproducibility

- All random seeds are fixed at 42. Every model is scored on the same 15 outer folds.
- TF-IDF fitting, chi-square selection and hyperparameter search (inner 3-fold CV on AP) all happen inside each training fold.
- Use scikit-learn 1.6.1 (pinned in `requirements.txt`): newer versions give slightly different random-forest results.
- The DistilBERT notebooks ran on Colab T4 GPUs with PyTorch 2.11.0 (notebooks 1 to 3) and 2.14.1 (Notebook 5). Versions of the other packages were not recorded.
- DistilBERT results can vary slightly between GPU runs.

## Ethics

Both datasets are public and de-identified. This repository contains no tweets or posts. Some notebooks write files that do contain texts, named `PRIVATE_*` (for example `PRIVATE_errors_for_manual_review.csv`); `.gitignore` excludes them, and they must not be shared.

The models here are research artefacts. Do not use them to screen real people.

If you or someone you know is struggling, please contact a local crisis line or emergency services.

## Citation

If you use this code, please cite the paper (details will be added on publication):

```
S. M. M. Zaki, "How Much Suicidal-Ideation Detection Accuracy Survives Leakage-Free and
Cross-Dataset Evaluation? A Case Study of One Public Twitter Benchmark," IEEE Access, under review, 2026.
```

## License

Code is released under the MIT License (see `LICENSE`). The datasets keep their original licences.
