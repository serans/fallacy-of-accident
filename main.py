# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "en-core-web-trf",
#     "nltk>=3.10.0",
#     "pandas>=3.0.5",
#     "spacy>=3.8.14",
#     "spacy-transformers>=1.4.0",
# ]
#
# [tool.uv.sources]
# en-core-web-trf = { url = "https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl" }
# ///
"""
Fallacy of accident (FA) detection in Alzheimer's preclinical paper titles.

A title commits FA iff it is a *statement* (its parse binds a subject to a
predicate) and *unqualified* (no word of it belongs to the animal lexicon).

The statement condition is shared; three versions of the unqualified condition
are compared, from least to most general: regex, lemmas, WordNet.
"""

from pathlib import Path
import re

import nltk
import spacy
import pandas as pd
from nltk.corpus import wordnet as wn

# NLTK >=3.10 sandboxes data I/O to directories registered in `nltk.data.path`
# (see nltk/pathsec.py), so the corpus dir must be registered before downloading.
NLTK_DATA_DIR = Path(__file__).parent / ".nltk_data"
NLTK_DATA_DIR.mkdir(exist_ok=True)
nltk.data.path.insert(0, str(NLTK_DATA_DIR))

print("Setting up environment",)
try:
    nltk.data.find("corpora/wordnet.zip")
except LookupError:
    nltk.download("wordnet", download_dir=str(NLTK_DATA_DIR), quiet=True)

print("Loading pipeline")
transformer_pipeline = spacy.load("en_core_web_trf")

print("Reading data")
df = pd.read_csv("accident_dataset.csv")

results = []

def evaluate_model(version, qualifications, statements):
    """Score one version of the unqualified condition against the gold labels."""
    print("evaluating", version)
    qualifications = pd.Series(list(qualifications), index=df.index).astype(int)
    fallacies = ((statements == 1) & (qualifications == 0)).astype(int)
    df[f"fallacy_{version}"] = fallacies # added to print mismatches

    gold = df["is_fallacy"]
    tp = int(((fallacies == 1) & (gold == 1)).sum())
    fp = int(((fallacies == 1) & (gold == 0)).sum())
    fn = int(((fallacies == 0) & (gold == 1)).sum())
    tn = int(((fallacies == 0) & (gold == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    results.append(dict(version=version, tp=tp, fp=fp, fn=fn, tn=tn,
                        precision=precision, recall=recall, f1=f1,
                        accuracy=(tp + tn) / len(gold)))

def report():
    """Confusion matrices and per-version metrics for the fallacy class."""
    print("\nRESULTS")
    for r in results:
        print(f"\n{r['version']}")
        print(f"{'':17}predicted")
        print(f"{'':15}fallacy    not")
        print(f"  gold fallacy {r['tp']:>7}{r['fn']:>7}")
        print(f"  gold not     {r['fp']:>7}{r['tn']:>7}")

    print(f"\n{'Version':<10}{'Prec':>7}{'Rec':>7}{'F1':>7}{'FP':>5}{'FN':>5}{'Acc':>9}")
    for r in results:
        print(f"{r['version']:<10}{r['precision']:>7.2f}{r['recall']:>7.2f}"
              f"{r['f1']:>7.2f}{r['fp']:>5}{r['fn']:>5}{r['accuracy']:>8.2%}")

def is_statement_doc(doc):
    type_subject = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
    type_verb = {"aux", "auxpass"}
    for token in doc:
        dependency = {child.dep_ for child in token.children}

        has_subject = bool(dependency.intersection(type_subject))
        has_predicate = bool(dependency.intersection(type_verb)) or token.pos_ in {"VERB", "AUX"}

        if has_subject and has_predicate:
            return True
    return False

##########################
# Version 1: Regex       #
##########################
"""
A regular expression listing "mice" and related terms. The most accurate on our
data, but heavily hard-coded on the domain.
"""

qualification = re.compile(r"\b(mice|mouse|murine|rats?|rodents?|animals?)\b", re.IGNORECASE)
word = re.compile(r"[A-Za-z]+")

def has_qualification_regex(title):
    return qualification.search(title) is not None

docs = list(transformer_pipeline.pipe(df["title"].str.lower()))

statements = pd.Series([is_statement_doc(doc) for doc in docs], index=df.index).astype(int)
evaluate_model("Regex", df["title"].apply(has_qualification_regex), statements)


##########################
# Version 2: Lemmas      #
##########################
"""
The spaCy model's lemmatiser, to avoid listing every variant. Still
domain-specific, and it fails to normalise several animal mentions, so qualified
claims get wrongly flagged as fallacies.
"""
ANIMAL_LEMMAS = {"mouse", "rat", "rodent", "animal"}
ANIMAL_ADJECTIVES = {"murine"}


def has_qualification_lemma_doc(doc) -> bool:
    return any(
        token.lemma_.lower() in ANIMAL_LEMMAS
        or token.text.lower() in ANIMAL_ADJECTIVES
        for token in doc
    )


evaluate_model("Lemmas", [has_qualification_lemma_doc(doc) for doc in docs], statements)

##########################
# Version 3: WordNet     #
##########################
"""
Rather than enumerating animal terms, check whether any word in the title is
classified as an animal concept, excluding meanings that denote human beings
(qua members of the animal kingdom). Adds a semantic component to the
qualification condition and generalises beyond mice.
"""
def wordnet_category_synsets():
    try:
        return {
            "animal": wn.synset("animal.n.01"),
            "human": {wn.synset("homo.n.02"), wn.synset("person.n.01")},
        }
    except LookupError as error:
        raise RuntimeError(
            f"WordNet corpus is missing from {NLTK_DATA_DIR}. "
            "Delete that directory and re-run to trigger a fresh download."
        ) from error

def is_non_human_animal_word(term: str) -> bool:
    if not term:
        return False

    try:
        synsets = wn.synsets(term.lower(), pos=wn.NOUN)
    except LookupError as error:
        wordnet_category_synsets()
        raise error
    if not synsets:
        return False

    synset = synsets[0]
    categories = wordnet_category_synsets()
    return (
        synset == categories["animal"] or synset.lexname() == "noun.animal"
    ) and synset not in categories["human"]


def has_qualification_wordnet(title: str) -> bool:
    return any(
        not token.isupper() and is_non_human_animal_word(token)
        for token in word.findall(title)
    )

evaluate_model("WordNet", df["title"].apply(has_qualification_wordnet), statements)

report()
