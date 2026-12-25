"""Label audit (Section V-G, Table XV): agreement of two annotators and disagreement with the dataset labels.

Run from this folder: python label_audit.py
Needs numpy and pandas. Texts are not included; idx is the row number in tweet_items.csv,
test_item the row number in the Reddit test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
tweets = pd.read_csv(HERE / 'audit_tweets.csv')
titles = pd.read_csv(HERE / 'audit_titles.csv')
scores = pd.read_csv(HERE.parent / 'results_revision_bert' / 'tweet_item_scores.csv.gz')
first = scores[(scores.Run == 'main') & (scores.Split < 5)].set_index('idx').score
tweets['bert'] = (first.reindex(tweets.idx).values >= 0.5).astype(int)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe)


def kappa_ci(a, b, n=2000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            out.append(kappa(a[i], b[i]))
    return np.percentile(out, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, centre - half), centre + half


random_tweets = tweets[tweets.in_random_150 == 1]
for name, t in [('224 tweets', tweets), ('150 random tweets', random_tweets), ('100 titles', titles)]:
    lo, hi = kappa_ci(t.annotator_A, t.annotator_B)
    print(f'{name:<18} agreement {(t.annotator_A == t.annotator_B).mean():.3f}  '
          f'kappa {kappa(t.annotator_A, t.annotator_B):.2f} ({lo:.2f} to {hi:.2f})')

print('\nTable XV')
groups = [
    ('Random tweets, labelled suicidal', random_tweets[random_tweets.benchmark_label == 1]),
    ('Random tweets, labelled not suicidal', random_tweets[random_tweets.benchmark_label == 0]),
    ("DistilBERT's missed texts", tweets[(tweets.benchmark_label == 1) & (tweets.bert == 0)]),
    ("DistilBERT's false alarms", tweets[(tweets.benchmark_label == 0) & (tweets.bert == 1)]),
    ('Titles, r/SuicideWatch', titles[titles.subreddit_label == 1]),
    ('Titles, other forums', titles[titles.subreddit_label == 0]),
]
for name, t in groups:
    yes = ((t.annotator_A == 'Yes') & (t.annotator_B == 'Yes')).sum()
    no = ((t.annotator_A == 'No') & (t.annotator_B == 'No')).sum()
    print(f'{name:<38} n {len(t):>3}  both Yes {yes:>3}  both No {no:>3}  other {len(t) - yes - no:>3}')

pos = random_tweets[random_tweets.benchmark_label == 1]
k = ((pos.annotator_A == 'No') & (pos.annotator_B == 'No')).sum()
print('\nLabelled suicidal, both No: {}/{} = {:.1%} ({:.1%} to {:.1%})'.format(k, len(pos), k / len(pos), *wilson(k, len(pos))))
print('Label contradicted by both: {}/{} = {:.1%} ({:.1%} to {:.1%})'.format(k, len(random_tweets), k / len(random_tweets), *wilson(k, len(random_tweets))))
