"""Text cleaning with NLTK and spaCy."""

import re
from functools import lru_cache

import nltk
import structlog

logger = structlog.get_logger(__name__)

_NLTK_PACKAGES = ("punkt", "punkt_tab", "stopwords", "wordnet")


def _ensure_nltk_data() -> None:
  for package in _NLTK_PACKAGES:
    try:
      if package.startswith("punkt"):
        nltk.data.find(f"tokenizers/{package}")
      elif package == "stopwords":
        nltk.data.find("corpora/stopwords")
      elif package == "wordnet":
        nltk.data.find("corpora/wordnet")
    except LookupError:
      nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def _get_nlp():
  import spacy

  try:
    return spacy.load("en_core_web_sm")
  except OSError:
    logger.warning("spacy_model_missing", hint="Run: python -m spacy download en_core_web_sm")
    return spacy.blank("en")


class TextCleaner:
  def __init__(self) -> None:
    _ensure_nltk_data()
    self._nlp = _get_nlp()
    from nltk.corpus import stopwords

    self._stopwords = set(stopwords.words("english"))

  def clean(self, text: str) -> str:
    if not text or not text.strip():
      return ""

    text = self._normalize_whitespace(text)
    text = self._remove_noise(text)
    text = self._lemmatize(text)
    return text.strip()

  def _normalize_whitespace(self, text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

  def _remove_noise(self, text: str) -> str:
    text = re.sub(r"[^\w\s.,;:!?\-'\"()/|@#%&]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

  def _lemmatize(self, text: str) -> str:
    doc = self._nlp(text[:1_000_000])
    tokens: list[str] = []
    for token in doc:
      if token.is_space or token.is_punct:
        continue
      lemma = token.lemma_.lower()
      if lemma in self._stopwords or len(lemma) < 2:
        continue
      tokens.append(lemma)
    return " ".join(tokens) if tokens else text
