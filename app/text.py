import re

ABBREVIATIONS = {
    "t2dm": "type 2 diabetes mellitus",
    "dm": "diabetes mellitus",
    "ckd": "chronic kidney disease",
    "esrd": "end stage renal disease",
    "htn": "hypertension",
    "chf": "congestive heart failure",
    "hf": "heart failure",
    "hfref": "heart failure reduced ejection fraction",
    "lvef": "left ventricular ejection fraction",
    "mi": "myocardial infarction",
    "copd": "chronic obstructive pulmonary disease",
    "mdd": "major depressive disorder",
    "bp": "blood pressure",
}

STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from had has have he her his how
    i if in into is it its me my no nor not of on or our she should so than that the their them then
    there these they this to was we were what when where which who whom why will with would you your
    s any all also per via based given below above about under over only just""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_SUFFIXES = ("ations", "ation", "ions", "ion", "ings", "ing", "ies", "es", "ed", "ly", "s")


def stem(word: str) -> str:
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word[:6]


def raw_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def terms(text: str, expand: bool = True) -> list[str]:
    out = []
    for token in raw_tokens(text):
        out.append(stem(token))
        if expand and token in ABBREVIATIONS:
            out.extend(stem(t) for t in raw_tokens(ABBREVIATIONS[token]))
    return out


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


MEMBER_ID = re.compile(r"\bMOCK-\d{4}\b", re.IGNORECASE)
ICD10_CODE = re.compile(r"\b[A-Z]\d[0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")
HCC_MENTION = re.compile(r"\bHCC(?:\s+V\d+)?(?:\s+category)?\s+(\d{1,3})\b", re.IGNORECASE)
NEGATIONS = {"no", "not", "denies", "denied", "without", "negative", "never", "none"}
