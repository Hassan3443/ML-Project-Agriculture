from __future__ import annotations

import io
import re
import string

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog

IMAGE_SIZE = (128, 128)

HOG_KWARGS = dict(
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)

COLOR_BINS = 16


def load_image(source, size=IMAGE_SIZE) -> np.ndarray:
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    img = Image.open(source).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def extract_image_features(image: np.ndarray, color_bins: int = COLOR_BINS) -> np.ndarray:
    gray = rgb2gray(image)
    hog_vec = hog(gray, **HOG_KWARGS)

    hsv = np.asarray(Image.fromarray((image * 255).astype(np.uint8)).convert("HSV"), dtype=np.float32) / 255.0
    hist = [np.histogram(hsv[..., c], bins=color_bins, range=(0.0, 1.0), density=True)[0] for c in range(3)]
    hist_vec = np.concatenate(hist) / 3.0

    return np.concatenate([hog_vec, hist_vec]).astype(np.float32)


_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_NUMBERS = re.compile(r"\d+")
_WS = re.compile(r"\s+")
_EXTRA_PUNCT = "«»–—…،؛؟"
_PUNCT = str.maketrans({c: " " for c in string.punctuation + _EXTRA_PUNCT})

ARABIC_STOPWORDS = {
    "في", "من", "على", "إلى", "عن", "أن", "إن", "كان", "كانت", "هذا", "هذه", "ذلك", "التي", "الذي",
    "مع", "بين", "بعد", "قبل", "كل", "أو", "و", "كما", "قد", "لا", "ما", "هو", "هي", "تم", "وقد",
    "أي", "أيضا", "أيضاً", "حتى", "عند", "لقد", "هناك", "منذ", "خلال", "دون", "غير", "بن", "ابن",
}

SPANISH_STOPWORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para", "con", "una",
    "su", "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o", "este", "sí", "porque", "esta", "entre",
    "cuando", "muy", "sin", "sobre", "también", "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos",
    "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto",
}

FRENCH_STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "est", "que", "qui", "dans", "pour",
    "pas", "sur", "au", "aux", "avec", "ce", "ces", "il", "elle", "ils", "elles", "nous", "vous", "son",
    "sa", "ses", "leur", "plus", "par", "se", "ne", "au", "été", "être", "ont", "cette", "comme", "mais",
}

PORTUGUESE_STOPWORDS = {
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com", "não", "uma", "os", "no", "se",
    "na", "por", "mais", "as", "dos", "como", "mas", "ao", "ele", "das", "à", "seu", "sua", "ou", "ser",
    "quando", "muito", "há", "nos", "já", "está", "eu", "também", "só", "pelo", "pela", "até", "isso",
}

RUSSIAN_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она", "так",
    "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было",
    "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг",
    "ли", "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять", "уж",
    "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они", "тут", "где", "есть",
    "надо", "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего",
}

MULTILINGUAL_STOPWORDS = SPANISH_STOPWORDS | FRENCH_STOPWORDS | PORTUGUESE_STOPWORDS | RUSSIAN_STOPWORDS

_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
_TATWEEL = re.compile(r"\u0640")


def normalise_arabic(text: str) -> str:
    text = _ARABIC_DIACRITICS.sub("", text)
    text = _TATWEEL.sub("", text)
    for src, dst in (("أإآ", "ا"), ("ى", "ي"), ("ة", "ه")):
        for ch in src:
            text = text.replace(ch, dst)
    return text


def build_stopwords(extra=None) -> set[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words = set(ENGLISH_STOP_WORDS) | ARABIC_STOPWORDS | MULTILINGUAL_STOPWORDS
    if extra:
        words |= set(extra)
    return normalise_stopwords(words)


def normalise_stopwords(words) -> set[str]:
    return {normalise_arabic(w.lower()) for w in words}


def clean_text(text: str, stopwords: set[str] | None = None) -> str:
    if not isinstance(text, str):
        return ""
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = text.lower()
    text = normalise_arabic(text)
    text = _NUMBERS.sub(" ", text)
    text = text.translate(_PUNCT)
    tokens = [t for t in text.split() if len(t) > 1]
    if stopwords:
        tokens = [t for t in tokens if t not in stopwords]
    return _WS.sub(" ", " ".join(tokens)).strip()
