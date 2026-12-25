# Results

Each notebook writes its tables here when run:

| Folder | Notebook |
| --- | --- |
| `results_nlp/` | `NLP_PartB_LeakageFree.ipynb` |
| `results_cross/` | `NLP_Notebook2_CrossDataset.ipynb` |
| `results_artefacts/` | `NLP_Notebook3_DatasetArtefacts.ipynb` |
| `results_revision_classical/` | `notebooks/NLP_Notebook4_Revision_TFIDF.ipynb` (included) |
| `results_revision_bert/` | `notebooks/NLP_Notebook5_Revision_DistilBERT.ipynb` (included) |
| `label_audit/` | `label_audit/label_audit.py` (included) |

The two revision folders hold scores, labels and row numbers only, no texts. `results_revision_classical/run_log.txt` is the printed output of the Notebook 4 run.

Files whose names start with `PRIVATE_` contain texts from the datasets. They are excluded by `.gitignore` and must not be published.
