"""Question-only concepts. spaCy is optional and never silently downloaded."""

import re
from functools import lru_cache

STOP = set(
    (
        "a an the and or how why when where who what which relative many much is there are "
        "these those it its of in on to with left right beside behind above below "
        "under next near at by this that can you see shown image picture photo "
        "color colour does do have has wearing describe please tell me about"
    ).split()
)


@lru_cache(maxsize=1)
def parser():
    import spacy

    return spacy.load("en_core_web_sm")


def extract(question, mode="rules"):
    text = question.lower()
    if mode == "spacy":
        candidates = (
            [t.text for t in c if t.pos_ in {"ADJ", "NOUN", "PROPN", "NUM"}]
            for c in parser()(text).noun_chunks
        )
    else:
        candidates, phrase = [], []
        for token in re.findall(r"[\w'-]+|[^\w\s]", text) + ["."]:
            if token in STOP or not token[0].isalnum():
                if phrase:
                    candidates.append(phrase)
                phrase = []
            else:
                phrase.append(token)
    phrases = (" ".join(w for w in c if w not in STOP) for c in candidates)
    return list(dict.fromkeys(p for p in phrases if p))[:8]


def claim_token(text, mode):
    # Streaming approximation: POS on a single decoded piece is fallible.
    if mode == "none":
        return False
    if mode == "all":
        return True
    if not re.search(r"\w", text):
        return False
    if mode == "spacy":
        return any(
            t.pos_ in {"NUM", "NOUN", "PROPN", "ADJ", "VERB", "ADP"} or t.lower_ in {"yes", "no"}
            for t in parser()(text.strip())
        )
    return text.strip().lower() not in {"a", "the", "and", "is", "of", "an", "are", "it"}
