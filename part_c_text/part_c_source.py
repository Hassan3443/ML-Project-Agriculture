# %% [markdown]
# # Part C - Text data: wheat-news relevance classification
#
# **Dataset:** *AMIS Wheat Commodity Media Dataset* (`faodl/amis-agri-wheat`, Hugging Face,
# https://huggingface.co/datasets/faodl/amis-agri-wheat). News chunks from seven languages, each labelled for whether
# its main content is about the wheat commodity (production, trade, prices, policy). The released files are train
# (3,622), validation (759) and test (762); we pool them into the 5,143-row raw table and make our own split.
#
# **Why this dataset:** the brief asks for at least 1,000 labelled texts. This one has 5,143, two classes, and a large
# Arabic share, which lets us do language-aware preprocessing as the brief's bonus item describes.
#
# **Models:** Logistic Regression and Linear SVM on TF-IDF features.

# %%
import json
import os
import re
import warnings
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import sys
sys.path.insert(0, "..")
from common.mlfeatures import build_stopwords, clean_text

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_DIR = "../data"
MODEL_DIR = "../models"
SHOT_DIR = "../screenshots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SHOT_DIR, exist_ok=True)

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
print("exact duplicate texts:", int(raw["chunk_text"].duplicated().sum()))
print("distinct articles (the id column is the article URL):", raw["id"].nunique())
print("chunks per article:")
print(raw.groupby("id").size().describe().round(1).to_string())

# %% [markdown]
# ## 2. Language groups
#
# The corpus is multilingual, so we tag each chunk by script: Arabic, Cyrillic, or Latin. The tag is used only for the
# error breakdown in section 9 and to check that the label rate is comparable across languages.

# %%
arabic_re = re.compile(r"[\u0600-\u06FF]")
cyrillic_re = re.compile(r"[\u0400-\u04FF]")

def script_of(text):
    arabic = len(arabic_re.findall(text))
    cyrillic = len(cyrillic_re.findall(text))
    if arabic > 0.2 * len(text):
        return "Arabic"
    if cyrillic > 0.2 * len(text):
        return "Cyrillic"
    return "Latin"

raw["script"] = raw["chunk_text"].apply(script_of)
print(raw["script"].value_counts().to_string())
print()
print("label rate by script:")
print(raw.groupby("script")["label"].agg(["mean", "size"]).round(3).to_string())

# %% [markdown]
# ## 3. Text cleaning
#
# Applied to every chunk: strip HTML tags, drop URLs, lowercase, normalise Arabic (remove diacritics and tatweel,
# unify alef/ya/ta-marbuta), remove digits and punctuation, drop one-character tokens, then remove stop-words from
# English, Arabic, Spanish, French, Portuguese and Russian lists. The stop-word lists are passed through the same Arabic
# normaliser as the text so entries such as "إلى" match the normalised "الي". The cleaning lives in
# `common/mlfeatures.py` so the GUI applies exactly the same function before predicting.

# %%
stopwords = build_stopwords()
print("stop-words after normalisation:", len(stopwords))
raw["clean"] = raw["chunk_text"].apply(lambda t: clean_text(t, stopwords))
raw["n_tokens"] = raw["clean"].str.split().str.len()
print(raw[["chunk_text", "clean"]].head(2).to_string(max_colwidth=100))
print("\ntokens per chunk after cleaning:")
print(raw["n_tokens"].describe().round(1).to_string())
print("\nchunks left empty by cleaning:", int((raw["n_tokens"] == 0).sum()))

# %% [markdown]
# ## 4. Splitting by article, not by chunk
#
# Chunks are pieces of articles: the same story is cut into several consecutive chunks that share wording and often
# share the label. A random split by chunk would put sibling chunks of one article in training and in test, and the
# model would be scored on text it has already read. So the split is made on the 4,000-odd distinct article URLs, and
# every chunk of an article lands on the same side. The trade-off is that class proportions are no longer exactly
# stratified, which we report.

# %%
articles = raw["id"].unique()
train_articles, rest_articles = train_test_split(articles, test_size=0.30, random_state=RANDOM_STATE)
val_articles, test_articles = train_test_split(rest_articles, test_size=0.50, random_state=RANDOM_STATE)

train_mask = raw["id"].isin(train_articles).to_numpy()
val_mask = raw["id"].isin(val_articles).to_numpy()
test_mask = raw["id"].isin(test_articles).to_numpy()

X_train, y_train = raw.loc[train_mask, "clean"].to_numpy(), raw.loc[train_mask, "label"].to_numpy()
X_val, y_val = raw.loc[val_mask, "clean"].to_numpy(), raw.loc[val_mask, "label"].to_numpy()
X_test, y_test = raw.loc[test_mask, "clean"].to_numpy(), raw.loc[test_mask, "label"].to_numpy()

for name, m in [("train", train_mask), ("validation", val_mask), ("test", test_mask)]:
    print(f"{name:<11} {m.sum():>4} chunks  {raw.loc[m, 'id'].nunique():>4} articles  "
          f"positive share {raw.loc[m, 'label'].mean():.1%}")

# %%
print("articles appearing on more than one side of the split:",
      len(set(train_articles) & set(test_articles)) + len(set(train_articles) & set(val_articles))
      + len(set(val_articles) & set(test_articles)))

# %% [markdown]
# ## 5. Feature extraction: word vs character TF-IDF
#
# Two candidates: word 1-2 grams and character 3-5 grams within word boundaries. The character variant matters for a
# multilingual corpus because Arabic and Russian are morphologically rich and a word-level vocabulary misses inflected
# forms. Each vectoriser is fitted on the training chunks only, and each is compared at its own best `C` so the
# comparison is not decided by a regularisation value that happens to favour one of them.

# %%
def best_c_for(vec_name, vec, y_tr, y_va, X_tr_text, X_va_text, grid=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
    A = vec.fit_transform(X_tr_text)
    B = vec.transform(X_va_text)
    rows = []
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=5000, random_state=RANDOM_STATE).fit(A, y_tr)
        rows.append({"vectorizer": vec_name, "C": C, "val_accuracy": accuracy_score(y_va, clf.predict(B))})
    return rows, len(vec.vocabulary_), A, B

word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)

word_rows, word_vocab, X_train_w, X_val_w = best_c_for("word 1-2gram", word_vec, y_train, y_val, X_train, X_val)
char_rows, char_vocab, X_train_c, X_val_c = best_c_for("char_wb 3-5gram", char_vec, y_train, y_val, X_train, X_val)

vec_table = pd.DataFrame(word_rows + char_rows)
print("word 1-2gram vocabulary:", word_vocab)
print("char_wb 3-5gram vocabulary:", char_vocab)
print(vec_table.pivot(index="C", columns="vectorizer", values="val_accuracy").round(4).to_string())
print()
print("best per vectoriser:")
print(vec_table.loc[vec_table.groupby("vectorizer")["val_accuracy"].idxmax()].to_string(index=False))

# %% [markdown]
# ## 6. Choosing the vectoriser and tuning C on the validation set

# %%
best_per_vec = vec_table.loc[vec_table.groupby("vectorizer")["val_accuracy"].idxmax()].sort_values(
    "val_accuracy", ascending=False).reset_index(drop=True)
best_vec_name = best_per_vec.iloc[0]["vectorizer"]
best_C_lr = float(best_per_vec.iloc[0]["C"])
print("chosen vectoriser:", best_vec_name, "at C =", best_C_lr,
      "(validation accuracy", round(float(best_per_vec.iloc[0]["val_accuracy"]), 4), ")")
print("runner-up:", best_per_vec.iloc[1]["vectorizer"], "at C =", best_per_vec.iloc[1]["C"],
      "(", round(float(best_per_vec.iloc[1]["val_accuracy"]), 4), ") - the gap is",
      int(round(abs(best_per_vec.iloc[0]["val_accuracy"] - best_per_vec.iloc[1]["val_accuracy"]) * len(y_val))),
      "texts out of", len(y_val))

tfidf = char_vec if best_vec_name.startswith("char") else word_vec
X_train_t = X_train_c if best_vec_name.startswith("char") else X_train_w
X_val_t = X_val_c if best_vec_name.startswith("char") else X_val_w
X_test_t = tfidf.transform(X_test)
print("final TF-IDF vocabulary size:", len(tfidf.vocabulary_))
print("feature matrix:", X_train_t.shape, "| non-zero entries:", X_train_t.nnz)

# %% [markdown]
# ## 7. Model 2 - Linear SVM: tuning C on the validation set

# %%
svm_rows = []
for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    clf = LinearSVC(C=C, max_iter=20000, random_state=RANDOM_STATE).fit(X_train_t, y_train)
    svm_rows.append({"C": C, "val_accuracy": accuracy_score(y_val, clf.predict(X_val_t))})
    print(f"  C={C:<5} validation accuracy={svm_rows[-1]['val_accuracy']:.4f}")

svm_results = pd.DataFrame(svm_rows)
best_C_svm = float(svm_results.sort_values("val_accuracy", ascending=False).iloc[0]["C"])
print("\nchosen C =", best_C_svm)

# %% [markdown]
# ## 8. Final evaluation on the test set (one pass)
#
# Metrics: accuracy, confusion matrix, per-class precision/recall/F1, the majority-class baseline, a 95% confidence
# interval on accuracy, and a McNemar test on the two models' paired errors so the comparison is not a bare difference
# of two percentages.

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

lr_final = LogisticRegression(C=best_C_lr, max_iter=5000, random_state=RANDOM_STATE).fit(X_train_t, y_train)
svm_final = LinearSVC(C=best_C_svm, max_iter=20000, random_state=RANDOM_STATE).fit(X_train_t, y_train)

lr_pred = lr_final.predict(X_test_t)
svm_pred = svm_final.predict(X_test_t)
lr_acc, lr_cm = evaluate("Logistic Regression", y_test, lr_pred)
svm_acc, svm_cm = evaluate("Linear SVM", y_test, svm_pred)

# %%
n = len(y_test)
baseline = max(np.mean(y_test), 1 - np.mean(y_test))
se = np.sqrt(lr_acc * (1 - lr_acc) / n)
print(f"majority-class baseline accuracy: {baseline:.4f}")
print(f"95% interval on accuracy (normal approximation, n={n}): "
      f"{lr_acc:.4f} +/- {1.96 * se:.4f} for LR, {svm_acc:.4f} +/- {1.96 * np.sqrt(svm_acc * (1 - svm_acc) / n):.4f} for SVM")
print("training accuracy:",
      {"Logistic Regression": round(accuracy_score(y_train, lr_final.predict(X_train_t)), 4),
       "Linear SVM": round(accuracy_score(y_train, svm_final.predict(X_train_t)), 4)})

# %%
both_wrong = int(((lr_pred != y_test) & (svm_pred != y_test)).sum())
lr_only_wrong = int(((lr_pred != y_test) & (svm_pred == y_test)).sum())
svm_only_wrong = int(((lr_pred == y_test) & (svm_pred != y_test)).sum())
stat = (abs(lr_only_wrong - svm_only_wrong) - 1) ** 2 / max(lr_only_wrong + svm_only_wrong, 1)
p_value = float(chi2.sf(stat, df=1))
print(f"McNemar on the paired errors: LR wrong & SVM right = {lr_only_wrong}, SVM wrong & LR right = {svm_only_wrong}, "
      f"both wrong = {both_wrong}, chi2 = {stat:.3f}, p = {p_value:.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (name, cm, acc) in zip(axes, [("Logistic Regression", lr_cm, lr_acc), ("Linear SVM", svm_cm, svm_acc)]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False, xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_title(f"{name}\ntest accuracy = {acc:.3f}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
fig.tight_layout()
plt.savefig(f"{SHOT_DIR}/part_c_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Accuracy per language group, and the errors

# %%
test_scripts = raw.loc[test_mask, "script"].to_numpy()
per_script = pd.DataFrame({
    "chunks": pd.Series(test_scripts).value_counts(),
    "logistic_regression": pd.Series(lr_pred == y_test).groupby(test_scripts).mean(),
    "linear_svm": pd.Series(svm_pred == y_test).groupby(test_scripts).mean(),
})
per_script.round(3)

# %%
wrong = np.where(svm_pred != y_test)[0]
test_rows = raw.loc[test_mask].reset_index(drop=True)
print(f"{len(wrong)} of {n} test chunks are misclassified by the SVM")
for i in wrong[:4]:
    print(f"\n true={label_names[y_test[i]]:<18} pred={label_names[svm_pred[i]]}  script={test_scripts[i]}")
    print(" ", test_rows.loc[i, "chunk_text"][:200].replace("\n", " "))

# %% [markdown]
# ## 10. What the model keys on
#
# The winning vectoriser is a character n-gram model, so the coefficients belong to fragments of words, not to whole
# words: a single word like "wheat" or "blé" shows up as several overlapping fragments. We therefore print the strongest
# fragments and the words they come from, and read them as evidence of which languages and which topics the model uses.

# %%
feature_names = np.array(tfidf.get_feature_names_out())
coefs = svm_final.coef_[0]
order = np.argsort(coefs)
print("strongest fragments towards 'wheat related':")
print([feature_names[i] for i in order[-15:][::-1]])
print("\nstrongest fragments towards 'not wheat related':")
print([feature_names[i] for i in order[:15]])

if best_vec_name.startswith("word"):
    print("\nmost frequent tokens in the positive class (training chunks only):")
    print(Counter(" ".join(X_train[y_train == 1]).split()).most_common(12))

# %% [markdown]
# ## 11. Save the models for the GUI
#
# Each saved object is a pipeline (`TF-IDF -> classifier`) trained on cleaned text. The GUI applies
# `clean_text(text, build_stopwords())` from `common/mlfeatures.py` before calling `predict`, which is the same function
# and the same stop-word list used here, so the GUI sees exactly the text distribution the model was fitted on.

# %%
joblib.dump(Pipeline([("tfidf", tfidf), ("clf", lr_final)]), f"{MODEL_DIR}/part_c_logistic_regression.joblib")
joblib.dump(Pipeline([("tfidf", tfidf), ("clf", svm_final)]), f"{MODEL_DIR}/part_c_linear_svm.joblib")

metadata = {
    "label_names": label_names,
    "vectorizer": best_vec_name,
    "vocabulary_size": int(len(tfidf.vocabulary_)),
    "best_C_logistic_regression": best_C_lr,
    "best_C_linear_svm": best_C_svm,
    "test_accuracy": {"logistic_regression": float(lr_acc), "linear_svm": float(svm_acc),
                      "majority_baseline": float(baseline)},
    "split_sizes": {"train": int(train_mask.sum()), "validation": int(val_mask.sum()), "test": int(test_mask.sum())},
    "split_by_article": True,
    "n_texts": int(len(raw)),
    "n_articles": int(raw["id"].nunique()),
}
with open(f"{MODEL_DIR}/part_c_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))

# %% [markdown]
# ## 12. Bonus - Voting ensemble over the two models
#
# The brief gives bonus marks for combining models, provided the ensemble is compared with its base models on the same
# test set. Both base models are already tuned, so the ensemble has nothing new to fit: it simply takes the class that
# the majority of its members vote for. Hard voting is used because `LinearSVC` has no `predict_proba`, and inventing
# probabilities for it would make the combination something other than the plain vote the brief describes.
#
# The members are the exact configurations chosen in sections 6 and 7, refitted on the same training chunks, so the
# only thing that changes is how their two opinions are combined.

# %%
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import f1_score

voting = VotingClassifier(
    estimators=[
        ("logistic_regression", LogisticRegression(C=best_C_lr, max_iter=5000, random_state=RANDOM_STATE)),
        ("linear_svm", LinearSVC(C=best_C_svm, max_iter=20000, random_state=RANDOM_STATE)),
    ],
    voting="hard",
)
voting.fit(X_train_t, y_train)

validation_table = pd.DataFrame([
    {"model": "Logistic Regression", "validation_accuracy": accuracy_score(y_val, lr_final.predict(X_val_t))},
    {"model": "Linear SVM", "validation_accuracy": accuracy_score(y_val, svm_final.predict(X_val_t))},
    {"model": "Voting ensemble", "validation_accuracy": accuracy_score(y_val, voting.predict(X_val_t))},
])
print(validation_table.round(4).to_string(index=False))
print()

voting_val = accuracy_score(y_val, voting.predict(X_val_t))
better_base = max(accuracy_score(y_val, lr_final.predict(X_val_t)), accuracy_score(y_val, svm_final.predict(X_val_t)))
print(f"best base model on validation = {better_base:.4f}, ensemble = {voting_val:.4f}")
print("the ensemble beats the best base model on validation:", bool(voting_val > better_base))
print("so it is carried forward for the comparison the brief asks for, not adopted as the final model.")

# %% [markdown]
# ## 13. Bonus - the ensemble against the base models on the test set
#
# One table, one test set, three models. The paired-error test says whether the vote actually differs from its better
# member or only reproduces it.

# %%
voting_pred = voting.predict(X_test_t)
voting_acc, voting_cm = evaluate("Voting ensemble (Logistic Regression + Linear SVM, hard)", y_test, voting_pred)

ensemble_table = pd.DataFrame([
    {"model": "Logistic Regression", "test_accuracy": lr_acc,
     "macro_f1": f1_score(y_test, lr_pred, average="macro"),
     "positive_f1": f1_score(y_test, lr_pred, pos_label=1)},
    {"model": "Linear SVM", "test_accuracy": svm_acc,
     "macro_f1": f1_score(y_test, svm_pred, average="macro"),
     "positive_f1": f1_score(y_test, svm_pred, pos_label=1)},
    {"model": "Voting ensemble", "test_accuracy": voting_acc,
     "macro_f1": f1_score(y_test, voting_pred, average="macro"),
     "positive_f1": f1_score(y_test, voting_pred, pos_label=1)},
])
print(ensemble_table.round(4).to_string(index=False))

# %%
def mcnemar_between(pred_a, pred_b, y_true):
    a_only = int(((pred_a != y_true) & (pred_b == y_true)).sum())
    b_only = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    stat = (abs(a_only - b_only) - 1) ** 2 / max(a_only + b_only, 1)
    return a_only, b_only, float(chi2.sf(stat, df=1))


for name, base_pred in [("Logistic Regression", lr_pred), ("Linear SVM", svm_pred)]:
    a_only, b_only, p = mcnemar_between(voting_pred, base_pred, y_test)
    print(f"ensemble vs {name}: ensemble wrong and base right = {a_only}, base wrong and ensemble right = {b_only}, p = {p:.4f}")

print()
print("chunks where the ensemble and the Logistic Regression model disagree:",
      int((voting_pred != lr_pred).sum()), "of", n)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, (name, cm, acc) in zip(axes, [("Logistic Regression", lr_cm, lr_acc),
                                      ("Linear SVM", svm_cm, svm_acc),
                                      ("Voting ensemble", voting_cm, voting_acc)]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False, xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_title(f"{name}\ntest accuracy = {acc:.3f}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
fig.tight_layout()
plt.savefig(f"{SHOT_DIR}/part_c_ensemble_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 14. Bonus - the Arabic subset on its own
#
# The corpus is multilingual and the cleaning already handles Arabic script, so the Arabic chunks can be scored
# separately to show the model is not only working on the Latin text. This is a slice of the same test set, not a
# separate Arabic dataset, so it earns only part of the third bonus item and is reported as a slice.

# %%
test_scripts = raw.loc[test_mask, "script"].to_numpy()
arabic_mask = test_scripts == "Arabic"
print("chunks per script in the test set:", dict(pd.Series(test_scripts).value_counts()))

ARABIC_MINIMUM = 100
if int(arabic_mask.sum()) >= ARABIC_MINIMUM:
    arabic_table = pd.DataFrame([
        {"model": "Logistic Regression", "arabic_test_accuracy": accuracy_score(y_test[arabic_mask], lr_pred[arabic_mask]),
         "chunks": int(arabic_mask.sum())},
        {"model": "Linear SVM", "arabic_test_accuracy": accuracy_score(y_test[arabic_mask], svm_pred[arabic_mask]),
         "chunks": int(arabic_mask.sum())},
        {"model": "Voting ensemble", "arabic_test_accuracy": accuracy_score(y_test[arabic_mask], voting_pred[arabic_mask]),
         "chunks": int(arabic_mask.sum())},
    ])
    print(arabic_table.round(4).to_string(index=False))
    print()
    print("accuracy on the non-Arabic chunks of the same test set:")
    print("Logistic Regression", round(accuracy_score(y_test[~arabic_mask], lr_pred[~arabic_mask]), 4),
          "| Linear SVM", round(accuracy_score(y_test[~arabic_mask], svm_pred[~arabic_mask]), 4),
          "| Voting ensemble", round(accuracy_score(y_test[~arabic_mask], voting_pred[~arabic_mask]), 4))
else:
    print(f"only {int(arabic_mask.sum())} Arabic chunks in the test set, below the {ARABIC_MINIMUM} needed to read a")
    print("rate without it being noise, so no Arabic-only number is reported.")

# %% [markdown]
# ## 15. What the numbers say
#
# The two models land at 83.4% (Logistic Regression) and 83.5% (Linear SVM) on 757 test chunks, against a 62.0%
# majority-class baseline. The gap between them is one text out of 757, and McNemar on their paired errors gives p = 1.0,
# so they are the same model as far as this test set can tell. Both are slightly better at rejecting unrelated news than
# at catching wheat news (recall 0.86 on the negative class against 0.79 on the positive one), which is what a 39/61
# class imbalance produces when the classes overlap.
#
# The split is grouped by article, and no article appears on two sides, so these numbers are not inflated by sibling
# chunks. Within an article the labels are assigned per chunk, so chunks of one story can carry different labels (the
# first rows of section 1 show a Russian wheat-export headline whose chunks are labelled 1, 1 and 0). That label noise
# sets a ceiling no model here can cross, and it shows in the errors: several misclassified chunks are plainly about
# wheat.
#
# The character n-gram vectoriser wins by 9 texts out of 742 over the word vectoriser, which should be read as a tie. The
# accuracy per language group in section 9 spreads about four points, from 0.82 on Latin text to 0.87 on Cyrillic, which
# is inside the +/-2.7 point interval on the overall figure - the models handle the three scripts about equally well
# rather than favouring one. Training accuracy is 0.996 for both models, so the 108,602-feature matrix is memorised in
# full while held-out accuracy stays at 0.83: this is a high-variance regime, and regularisation is doing the work.
#
# The voting ensemble in sections 12 and 13 did not improve anything, and the numbers say so at every stage. On the
# validation set it scores 0.8410 against 0.8450 for Logistic Regression, so it is already behind its own best member
# before the test set is touched. On the test set it edges ahead at 0.8362 against 0.8349 and 0.8336, which is one text
# out of 757 over the better base model, and McNemar on the paired errors gives p = 0.68 against Logistic Regression and
# p = 1.00 against the SVM. The ensemble and Logistic Regression disagree on six chunks in total. That is the expected
# result for hard voting between two linear models fitted on the same 108,602 features: when both members make nearly
# the same mistakes, a majority vote has almost nothing to correct. The honest reading is that voting bought no accuracy
# here, and the reason is that the two members are not diverse enough for the combination to help.
#
# The Arabic slice in section 14 is the one place where the corpus supports a language claim. Of the 757 test chunks,
# 122 are Arabic, and Logistic Regression scores 0.8525 on them against 0.8299 on the other 635, so the Arabic
# preprocessing is not costing accuracy. This is a slice of the multilingual test set rather than a separate Arabic
# dataset, so it should be read as evidence that the cleaning handles Arabic well, not as a standalone Arabic model.
