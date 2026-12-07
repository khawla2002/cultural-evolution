"""
Build a month x word table from the Kaggle arXiv metadata snapshot.

For every month, draw the SAME number of abstracts (N_PER_MONTH) at random,
then count in how many of them each word appears (presence/absence per abstract).
Constant N per month makes the Wright-Fisher drift null simple to defend.

Output (small, safe to put on GitHub):
  arxiv_word_counts.csv.gz  rows = words, columns = months, values = n abstracts containing the word
  arxiv_month_totals.csv    N per month (constant by design)

Run:  python build_arxiv_counts.py
Needs: pandas
"""
import json
import random
import re
from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime

import pandas as pd

PATH = "arxiv-metadata-oai-snapshot.json"   # path to the Kaggle file
START = "2015-01"                           # first month to keep
N_PER_MONTH = 8000                          # abstracts sampled per month
MIN_ABSTRACTS = 100                         # keep words found in >= this many sampled abstracts overall
SEED = 42

MATH = re.compile(r"\$.*?\$")               # strip inline LaTeX
WORD = re.compile(r"[a-z]{2,}")


def first_submission_month(rec):
    """Month of the FIRST version (v1). Do not use update_date: it is the last revision."""
    try:
        return parsedate_to_datetime(rec["versions"][0]["created"]).strftime("%Y-%m")
    except Exception:
        return None


def words_of(abstract):
    text = MATH.sub(" ", abstract.lower())
    return set(WORD.findall(text))


# ---- Pass 1: find which line numbers belong to which month ----
random.seed(SEED)
by_month = defaultdict(list)
with open(PATH, encoding="utf-8") as f:
    for i, line in enumerate(f):
        rec = json.loads(line)
        m = first_submission_month(rec)
        if m and m >= START and rec.get("abstract", "").strip():
            by_month[m].append(i)

# Keep only months with enough abstracts (drops the last, partial month automatically)
months = sorted(m for m, ids in by_month.items() if len(ids) >= N_PER_MONTH)
dropped = sorted(set(by_month) - set(months))
print(f"Keeping {len(months)} months ({months[0]} to {months[-1]}); dropped for too few abstracts: {dropped}")

selected = {}
for m in months:
    for i in random.sample(by_month[m], N_PER_MONTH):
        selected[i] = m

# ---- Pass 2: count words in the sampled abstracts only ----
counts = defaultdict(Counter)
with open(PATH, encoding="utf-8") as f:
    for i, line in enumerate(f):
        m = selected.get(i)
        if m is None:
            continue
        counts[m].update(words_of(json.loads(line)["abstract"]))

table = pd.DataFrame(counts).fillna(0).astype(int)[months]
table = table[table.sum(axis=1) >= MIN_ABSTRACTS]
table.to_csv("arxiv_word_counts.csv.gz")
pd.Series(N_PER_MONTH, index=months, name="n_abstracts").to_csv("arxiv_month_totals.csv")
print(f"Saved {table.shape[0]} words x {table.shape[1]} months")
