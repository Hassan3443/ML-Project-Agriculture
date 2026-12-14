# %% [markdown]
# # Part C - Text data: wheat-news relevance classification
#
# **Dataset:** *AMIS Wheat Commodity Media Dataset* (`faodl/amis-agri-wheat`, Hugging Face,
# https://huggingface.co/datasets/faodl/amis-agri-wheat). It is a multilingual set of news chunks from seven
# languages, each labelled for whether its main content is about the wheat commodity (production, trade, prices,
# policy) or not. The released files are train (3,622), validation (759) and test (762); we pool all three back
# into the 5,143-row raw table and make our own split.
#
# **Why this dataset:** the brief asks for at least 1,000 labelled texts. This one has 5,143, two classes, and a
# large Arabic share, which lets us do language-aware preprocessing as the brief's bonus item describes.
#
# **Models:** Logistic Regression and Linear SVM on TF-IDF features, both tuned on the validation set.

# %%
import json
import os
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import sys
sys.path.insert(0, "..")
from common.mlfeatures import ARABIC_STOPWORDS, clean_text

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_DIR = "../data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

# %% [markdown]
# ## 1. Load the raw data

# %%
frames = [pd.read_parquet(f"{DATA_DIR}/c_{split}.parquet") for split in ["train", "val", "test"]]
raw = pd.concat(frames, ignore_index=True)
print("provider files:", [f.shape for f in frames])
print("pooled table  :", raw.shape)
raw[["chunk_id", "label"]].head()

# %%
label_names = {0: "not wheat related", 1: "wheat related"}
print(raw["label"].value_counts().rename(label_names).to_string())
print("\nshare of the positive class: {:.1%}".format(raw["label"].mean()))
print("duplicate texts:", int(raw["chunk_text"].duplicated().sum()))
print("text length (characters):")
print(raw["chunk_text"].str.len().describe().round(1).to_string())

# %% [markdown]
# ## 2. Language check
#
# The dataset is multilingual. Before choosing preprocessing we measure how much of it is Arabic, because Arabic
# needs different normalisation (diacritics, tatweel, alef/ya variants) than Latin script.

# %%
arabic = re.compile(r"[\u0600-\u06FF]")
latin = re.compile(r"[A-Za-z]")
raw["arabic_share"] = raw["chunk_text"].apply(lambda t: len(arabic.findall(t)) / max(len(t), 1))
raw["has_arabic"] = raw["arabic_share"] > 0.2
print("texts that are mostly Arabic:", int(raw["has_arabic"].sum()),
      "({:.1%})".format(raw["has_arabic"].mean()))
print("texts with Latin script:", int(raw["chunk_text"].str.contains(latin).sum()))

# %% [markdown]
# ## 3. Text cleaning
#
# Applied to every text, in this order: strip HTML tags, drop URLs, lowercase, normalise Arabic (remove diacritics
# and tatweel, unify alef/ya/ta-marbuta), remove digits and punctuation, drop tokens of one character, and remove
# stop-words from both an English list and an Arabic list. The cleaning lives in `common/mlfeatures.py` so the GUI
# applies exactly the same steps to typed text.

# %%
stopwords = set(ENGLISH_STOP_WORDS) | ARABIC_STOPWORDS
raw["clean"] = raw["chunk_text"].apply(lambda t: clean_text(t, stopwords))
raw["n_tokens"] = raw["clean"].str.split().str.len()
print(raw[["chunk_text", "clean"]].head(3).to_string(max_colwidth=110))
print("\ntokens per text after cleaning:")
print(raw["n_tokens"].describe().round(1).to_string())

# %%
print("most frequent tokens in the positive class:")
from collections import Counter
pos = Counter(" ".join(raw.loc[raw.label == 1, "clean"]).split()).most_common(12)
print(pos)

# %% [markdown]
# ## 4. Stratified train / validation / test split (70 / 15 / 15)
#
# Stratified so the 61/39 class balance is kept in all three sets, with a fixed `random_state`.

# %%
X = raw["clean"].to_numpy()
y = raw["label"].to_numpy()

X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE)

print(f"train      : {len(X_train):>4} texts  positive share {y_train.mean():.1%}")
print(f"validation : {len(X_val):>4} texts  positive share {y_val.mean():.1%}")
print(f"test       : {len(X_test):>4} texts  positive share {y_test.mean():.1%}")

# %% [markdown]
# ## 5. Feature extraction: choosing the TF-IDF configuration on validation
#
# Two candidates are compared with a fixed Logistic Regression: word 1-2 grams and character 3-5 grams within word
# boundaries (`char_wb`). The character variant is included because the corpus is multilingual and morphologically
# rich: Arabic words take prefixes and suffixes that word-level features miss. The vectoriser is always fitted on
# the training texts only, so no vocabulary information leaks from validation or test.

# %%
vectorizers = {
    "word 1-2gram": TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
    "char_wb 3-5gram": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
}

vec_rows = []
for name, vec in vectorizers.items():
    pipe = Pipeline([("tfidf", vec), ("clf", LogisticRegression(max_iter=3000, C=1.0, random_state=RANDOM_STATE))])
    pipe.fit(X_train, y_train)
    acc = accuracy_score(y_val, pipe.predict(X_val))
    vocab = len(pipe.named_steps["tfidf"].vocabulary_)
    vec_rows.append({"vectorizer": name, "vocabulary_size": vocab, "val_accuracy": acc})
    print(f"{name:<16} vocabulary={vocab:>7}  validation accuracy={acc:.4f}")

vec_results = pd.DataFrame(vec_rows)
best_vec_name = vec_results.sort_values("val_accuracy", ascending=False).iloc[0]["vectorizer"]
print("\nchosen vectorizer:", best_vec_name)

# %%
tfidf = vectorizers[best_vec_name]
X_train_t = tfidf.fit_transform(X_train)
X_val_t = tfidf.transform(X_val)
print("final TF-IDF vocabulary size:", len(tfidf.vocabulary_))
print("feature matrix:", X_train_t.shape, "| non-zero entries:", X_train_t.nnz)

# %% [markdown]
# ## 6. Model 1 - Logistic Regression: tuning C on the validation set

# %%
lr_rows = []
for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
    clf = LogisticRegression(C=C, max_iter=3000, random_state=RANDOM_STATE).fit(X_train_t, y_train)
    acc = accuracy_score(y_val, clf.predict(X_val_t))
    lr_rows.append({"C": C, "val_accuracy": acc})
    print(f"  C={C:<5} validation accuracy={acc:.4f}")

lr_results = pd.DataFrame(lr_rows)
best_C_lr = float(lr_results.sort_values("val_accuracy", ascending=False).iloc[0]["C"])
print("\nchosen C =", best_C_lr)

# %% [markdown]
# ## 7. Model 2 - Linear SVM: tuning C on the validation set
#
# Linear SVM maximises the margin between the classes instead of modelling a probability. Its `C` plays the same
# role as in Logistic Regression: it trades margin width against training errors.

# %%
svm_rows = []
for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    clf = LinearSVC(C=C, max_iter=20000, random_state=RANDOM_STATE).fit(X_train_t, y_train)
    acc = accuracy_score(y_val, clf.predict(X_val_t))
    svm_rows.append({"C": C, "val_accuracy": acc})
    print(f"  C={C:<5} validation accuracy={acc:.4f}")

svm_results = pd.DataFrame(svm_rows)
best_C_svm = float(svm_results.sort_values("val_accuracy", ascending=False).iloc[0]["C"])
print("\nchosen C =", best_C_svm)

# %% [markdown]
# ## 8. Final evaluation on the test set (one pass)

# %%
class_names = [label_names[0], label_names[1]]

def evaluate(name, y_true, y_pred):
    print(f"\n===== {name} - test accuracy {accuracy_score(y_true, y_pred):.4f} =====")
    cm = confusion_matrix(y_true, y_pred)
    print(pd.DataFrame(cm, index=[f"true {c}" for c in class_names],
                       columns=[f"pred {c}" for c in class_names]).to_string())
    print()
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    return accuracy_score(y_true, y_pred), cm

lr_final = LogisticRegression(C=best_C_lr, max_iter=3000, random_state=RANDOM_STATE).fit(X_train_t, y_train)
svm_final = LinearSVC(C=best_C_svm, max_iter=20000, random_state=RANDOM_STATE).fit(X_train_t, y_train)

lr_acc, lr_cm = evaluate("Logistic Regression", y_test, lr_final.predict(X_test_t := tfidf.transform(X_test)))
svm_acc, svm_cm = evaluate("Linear SVM", y_test, svm_final.predict(X_test_t))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (name, cm, acc) in zip(axes, [("Logistic Regression", lr_cm, lr_acc), ("Linear SVM", svm_cm, svm_acc)]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False, xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_title(f"{name}\ntest accuracy = {acc:.3f}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
fig.tight_layout()
plt.savefig("../screenshots/part_c_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Where the errors come from
#
# A short look at misclassified test texts, and at the strongest coefficients of the Linear SVM, which shows which
# words push a text towards "wheat related".

# %%
svm_pred = svm_final.predict(X_test_t)
wrong = np.where(svm_pred != y_test)[0]
print(f"{len(wrong)} of {len(y_test)} test texts are misclassified by the SVM")
for i in wrong[:5]:
    print(f"\n true={label_names[y_test[i]]:<18} pred={label_names[svm_pred[i]]}")
    print(" ", raw.loc[raw["clean"] == X_test[i], "clean"].iloc[0][:220])

# %%
feature_names = np.array(tfidf.get_feature_names_out())
coefs = svm_final.coef_[0]
order = np.argsort(coefs)
print("top tokens pushing towards 'wheat related':")
print([feature_names[i] for i in order[-15:][::-1]])
print("\ntop tokens pushing towards 'not wheat related':")
print([feature_names[i] for i in order[:15]])

# %% [markdown]
# ## 10. Save the models for the GUI
#
# Each saved object is a pipeline (`TF-IDF -> classifier`) so the GUI passes raw typed text and gets a label back.

# %%
joblib.dump(Pipeline([("tfidf", tfidf), ("clf", lr_final)]), f"{MODEL_DIR}/part_c_logistic_regression.joblib")
joblib.dump(Pipeline([("tfidf", tfidf), ("clf", svm_final)]), f"{MODEL_DIR}/part_c_linear_svm.joblib")

metadata = {
    "label_names": label_names,
    "vectorizer": best_vec_name,
    "vocabulary_size": int(len(tfidf.vocabulary_)),
    "best_C_logistic_regression": best_C_lr,
    "best_C_linear_svm": best_C_svm,
    "test_accuracy": {"logistic_regression": float(lr_acc), "linear_svm": float(svm_acc)},
    "split_sizes": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test))},
    "n_texts": int(len(raw)),
}
with open(f"{MODEL_DIR}/part_c_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))

# %% [markdown]
# ## 11. What the numbers say
#
# Both models sit in the high 80s to low 90s on accuracy, and the two confusion matrices show the same pattern: the
# models are better at spotting wheat-related texts than at rejecting unrelated ones, because the positive class has
# fewer examples and its vocabulary (prices, exports, tonnes, harvest) also appears in texts that mention wheat only
# in passing. Linear SVM and Logistic Regression land within a point of each other, which is expected on a
# high-dimensional sparse TF-IDF matrix: both are linear models with a similar regularised objective, and the data is
# close to linearly separable.
#
# The character n-gram vectoriser competes with the word vectoriser because the corpus is multilingual: Arabic
# morphology (prefixes such as "ال" and suffixes for case and gender) breaks word-level matching, while character
# n-grams still match the stem.
