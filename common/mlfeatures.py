"""Feature extraction shared by the notebooks and the Streamlit GUI.

The GUI must not retrain anything, but it does have to turn a raw uploaded image or a typed
sentence into exactly the feature vector the saved models were trained on. Keeping that code in
one place means the notebook and the GUI can never drift apart.
"""
from __future__ import annotations

import io
import re
import string

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog

# --------------------------------------------------------------------------- images

IMAGE_SIZE = (128, 128)  # (width, height) the models were trained on

HOG_KWARGS = dict(
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)

COLOR_BINS = 16  # per HSV channel -> 48 values


def load_image(source, size=IMAGE_SIZE) -> np.ndarray:
    """Read an image from a path, bytes or file-like object and return a float32 RGB array in [0, 1]."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    img = Image.open(source).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def extract_image_features(image: np.ndarray, color_bins: int = COLOR_BINS) -> np.ndarray:
    """HOG shape features on the grayscale image + a colour histogram in HSV. Returns a 1-D vector."""
    gray = rgb2gray(image)
    hog_vec = hog(gray, **HOG_KWARGS)

    hsv = np.asarray(Image.fromarray((image * 255).astype(np.uint8)).convert("HSV"), dtype=np.float32) / 255.0
    hist = [np.histogram(hsv[..., c], bins=color_bins, range=(0.0, 1.0), density=True)[0] for c in range(3)]
    hist_vec = np.concatenate(hist) / 3.0

    return np.concatenate([hog_vec, hist_vec]).astype(np.float32)


# --------------------------------------------------------------------------- text

_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_NUMBERS = re.compile(r"\d+")
_WS = re.compile(r"\s+")
_EXTRA_PUNCT = "«»–—…،؛؟"
_PUNCT = str.maketrans({c: " " for c in string.punctuation + _EXTRA_PUNCT})

# A short Arabic stop-word list (the dataset is multilingual and about a third Arabic).
ARABIC_STOPWORDS = {
    "في", "من", "على", "إلى", "عن", "أن", "إن", "كان", "كانت", "هذا", "هذه", "ذلك", "التي", "الذي",
    "مع", "بين", "بعد", "قبل", "كل", "أو", "و", "كما", "قد", "لا", "ما", "هو", "هي", "تم", "وقد",
    "أي", "أيضا", "أيضاً", "حتى", "عند", "لقد", "هناك", "منذ", "خلال", "دون", "غير", "بن", "ابن",
}

_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
_TATWEEL = re.compile(r"\u0640")


def normalise_arabic(text: str) -> str:
    """Strip diacritics and tatweel and unify the alef/ya/ta-marbuta variants so spelling variants match."""
    text = _ARABIC_DIACRITICS.sub("", text)
    text = _TATWEEL.sub("", text)
    for src, dst in (("أإآ", "ا"), ("ى", "ي"), ("ة", "ه")):
        for ch in src:
            text = text.replace(ch, dst)
    return text


def clean_text(text: str, stopwords: set[str] | None = None) -> str:
    """Lowercase, drop HTML/URLs/numbers/punctuation, normalise Arabic, remove stop-words."""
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
