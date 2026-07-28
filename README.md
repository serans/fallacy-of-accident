# The Fallacy of Accident

Rule-based classifier for the fallacy of accident (FA) in Alzheimer's preclinical
paper titles. A title commits FA when it is a *statement* but *unqualified* — it makes
a claim without disclosing that the study was done on animals.

The statement condition is parsed with spaCy's `en_core_web_trf`. Three versions of the
unqualified condition are compared on the 620-title dataset: regex, lemmas, WordNet.
Code for the paper *The Fallacy of Accident: An NLP Application on Alzheimer's
Preclinical Journal Titles* (`paper.tex`).

## Run it

Requires only [uv](https://docs.astral.sh/uv/).

```bash
uv run main.py
```

That's the whole procedure — dependencies, Python, the spaCy model and the WordNet
corpus are all fetched automatically on first run (a few minutes; seconds thereafter).
Output reproduces Table 1 of the paper:

```
Version      Prec    Rec     F1   FP   FN      Acc
Regex        0.98   1.00   0.99    2    0  99.68%
Lemmas       0.62   1.00   0.77   79    0  87.26%
WordNet      0.98   0.97   0.98    2    4  99.03%
```

## Troubleshooting

**`Security Violation [Downloader._download_package]: Unauthorized path ...`** — you
tried to fetch WordNet manually. You don't need to; `main.py` does it. NLTK ≥3.10 ships
a path sandbox (`nltk/pathsec.py`, `ENFORCE = True`) that only permits writes under
`nltk.data.path`, `$NLTK_DATA`, `~/nltk_data`, `/usr/share/nltk_data` or the temp dir,
so `-d .venv/nltk_data` is refused regardless of how you invoke it. The script instead
registers its own `.nltk_data/` in `nltk.data.path` *before* downloading.

**`Resource 'wordnet' not found`** — the corpus is corrupt or partially downloaded. Run
`rm -rf .nltk_data && uv run main.py` to refetch.

**`FileNotFoundError: accident_dataset.csv`** — run from the project root; the path is
relative to the working directory.

**First run seems stuck** — `en_core_web_trf` is ~430 MB. Use `uv run --verbose main.py`
to see download progress.

