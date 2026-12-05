"""Text cleaning shared by the training notebook and the Streamlit app."""
import re
import html
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for _pkg, _path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

# Words that carry meaning for mental-health text, so they are NOT removed as stop-words
KEEP_WORDS = {"not", "no", "nor", "never", "i", "me", "my", "myself", "mine",
              "we", "our", "ourselves", "against", "very", "too", "more", "most", "only"}
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS
# leftover pieces of contractions that should also be dropped
STOP_WORDS |= {"s", "t", "d", "ll", "m", "re", "ve"}

CONTRACTIONS = [
    ("can't", "can not"), ("won't", "will not"), ("shan't", "shall not"),
    ("n't", " not"), ("'re", " are"), ("'s", " is"), ("'d", " would"),
    ("'ll", " will"), ("'ve", " have"), ("'m", " am"),
]

SLANG = {
    "idk": "i do not know", "u": "you", "ur": "your", "im": "i am", "ive": "i have",
    "dont": "do not", "cant": "can not", "wont": "will not", "didnt": "did not",
    "doesnt": "does not", "isnt": "is not", "wasnt": "was not", "couldnt": "could not",
    "pls": "please", "plz": "please", "bc": "because", "cuz": "because", "coz": "because",
    "rn": "right now", "tbh": "to be honest", "omg": "oh my god", "btw": "by the way",
    "imo": "in my opinion", "ppl": "people", "thx": "thanks", "abt": "about",
    "b4": "before", "gonna": "going to", "wanna": "want to", "gotta": "got to",
}

_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def _lemma(word):
    # noun form first ("feelings" -> "feeling"), then verb form ("feeling" -> "feel")
    return _lemmatizer.lemmatize(_lemmatizer.lemmatize(word, "n"), "v")


def clean_text(text, return_steps=False):
    """Clean one text. With return_steps=True also returns every intermediate step."""
    steps = [("0. Original", str(text))]

    t = html.unescape(str(text)).replace("’", "'").replace("‘", "'").lower()
    steps.append(("1. HTML decode + lowercase", t))

    t = re.sub(r"http\S+|www\.\S+", " ", t)
    steps.append(("2. Remove URLs", t))

    t = re.sub(r"\[(removed|deleted)\]", " ", t)
    t = re.sub(r"\b[ru]/\w+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    steps.append(("3. Remove Reddit refs / mentions", t))

    for short, full in CONTRACTIONS:
        t = t.replace(short, full)
    steps.append(("4. Expand contractions", t))

    t = re.sub(r"[^a-z\s]", " ", t)
    steps.append(("5. Remove numbers, punctuation, emojis", re.sub(r"\s+", " ", t).strip()))

    t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)
    steps.append(("6. Shorten stretched words", re.sub(r"\s+", " ", t).strip()))

    tokens = " ".join(SLANG.get(w, w) for w in t.split()).split()
    steps.append(("7. Normalise slang", " ".join(tokens)))

    tokens = [w for w in tokens if w in KEEP_WORDS or (w not in STOP_WORDS and len(w) > 1)]
    steps.append(("8. Remove stop-words (keep negations/pronouns)", " ".join(tokens)))

    tokens = [_lemma(w) for w in tokens]
    cleaned = " ".join(tokens)
    steps.append(("9. Lemmatisation", cleaned))

    return (cleaned, steps) if return_steps else cleaned
