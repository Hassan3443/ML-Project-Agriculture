# %% [markdown]
# # Part B - Image data: cassava leaf disease classification
#
# **Dataset:** *Cassava Leaf Disease Classification* (Kaggle,
# https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification). The full set is about
# 21,000 images in 5 classes; we work on a balanced subset of 1,500 images (300 per class, sampled with
# `random_state=42` by `scripts/prepare_image_subset.py`).
#
# **Classes (5):** Cassava Bacterial Blight (CBB), Cassava Brown Streak Disease (CBSD), Cassava Green Mottle (CGM),
# Cassava Mosaic Disease (CMD), Healthy.
#
# **Models:** Logistic Regression and KNN Classifier, plus K-Means whose clusters are named by their majority
# training label. Metrics: accuracy, confusion matrix, per-class precision/recall/F1, silhouette, ARI and NMI.

# %%
import glob
import json
import os
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report, confusion_matrix,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "..")
from common.mlfeatures import IMAGE_SIZE, extract_image_features, load_image

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_DIR = "../data/images/cassava"
MODEL_DIR = "../models"
SHOT_DIR = "../screenshots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SHOT_DIR, exist_ok=True)

# %%
class_dirs = sorted(d for d in glob.glob(f"{DATA_DIR}/*") if os.path.isdir(d))
label_map = {os.path.basename(d): os.path.basename(d).replace("Cassava___", "").replace("_", " ").title()
             for d in class_dirs}
print("classes found:")
for d in class_dirs:
    print(f"  {label_map[os.path.basename(d)]:<22} {len(glob.glob(d + '/*')):>4} images")

paths, labels = [], []
for d in class_dirs:
    files = sorted(glob.glob(d + "/*"))
    paths += files
    labels += [label_map[os.path.basename(d)]] * len(files)
labels = np.array(labels)
print("\ntotal images:", len(paths))
print(pd.Series(labels).value_counts().to_string())

# %% [markdown]
# ## 1. Exploratory data analysis
#
# Every image in this subset is 800x600, so a fixed resize is needed before any model can see them, and the 4:3
# aspect ratio has to be squeezed into a square. We look at a sample per class to see what the model has to separate.

# %%
from PIL import Image

sizes = pd.Series([Image.open(p).size for p in paths])
print("distinct original image sizes:", sizes.nunique())
print(sizes.value_counts().to_string())
print("\naspect ratio of the originals:", round(800 / 600, 3), "-> resized to", IMAGE_SIZE, "ratio",
      round(IMAGE_SIZE[0] / IMAGE_SIZE[1], 3))

# %%
fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
for ax, cls in zip(axes[0], sorted(set(labels))):
    p = [pp for pp, ll in zip(paths, labels) if ll == cls][0]
    ax.imshow(load_image(p))
    ax.set_title(cls, fontsize=9)
    ax.axis("off")
for ax, cls in zip(axes[1], sorted(set(labels))):
    p = [pp for pp, ll in zip(paths, labels) if ll == cls][5]
    ax.imshow(load_image(p))
    ax.axis("off")
fig.suptitle(f"Sample images after resizing to {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} and normalising to [0, 1]")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Preprocessing and feature extraction
#
# 1. **Resize** every image to 128x128 with bilinear interpolation. This squeezes the 4:3 original into a square,
#    which distorts the leaf slightly but keeps the whole frame.
# 2. **Normalise** pixel values from 0-255 to 0-1.
# 3. **Features:** flattened pixels would be 49,152 numbers per image, most of them redundant. We use HOG
#    (Histogram of Oriented Gradients) on the grayscale image with 9 orientations, 16x16 pixel cells and 2x2
#    cell blocks normalised with L2-Hys, which gives 1,764 values describing edge orientation, plus a 48-value HSV
#    colour histogram (16 bins per channel). Total: **1,812 features per image**.

# %%
t0 = time.time()
X = np.stack([extract_image_features(load_image(p)) for p in paths])
y = labels
print(f"feature matrix: {X.shape}  (extracted in {time.time() - t0:.1f}s)")
print(f"per-image feature vector: {X.shape[1]} = 1764 HOG + 48 colour-histogram")

# %% [markdown]
# ## 3. Stratified train / validation / test split (70 / 15 / 15)
#
# Stratified on the label so each class is 20% of every set, with a fixed `random_state`.

# %%
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE)

print(f"train      : {X_train.shape[0]:>4} images  {dict(pd.Series(y_train).value_counts().sort_index())}")
print(f"validation : {X_val.shape[0]:>4} images  {dict(pd.Series(y_val).value_counts().sort_index())}")
print(f"test       : {X_test.shape[0]:>4} images  {dict(pd.Series(y_test).value_counts().sort_index())}")

# %% [markdown]
# ## 4. How much signal is in these features?
#
# Before tuning anything we measure the ceiling: a majority-class baseline, then Logistic Regression on colour
# features only, on HOG only, and on both, each with and without PCA. All of it on the validation set, with the
# scaler and PCA fitted on the training rows. With 225 validation images one standard error is about 3 accuracy
# points, so differences smaller than that are noise and are treated as such.

# %%
scaler = StandardScaler().fit(X_train)
Xtr_s, Xval_s, Xte_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

HOG_DIM = 1764
ablations = []
ablations.append({"features": "majority class", "dim": 1,
                  "val_accuracy": accuracy_score(y_val, DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_val))})
for name, sl in [("colour only", slice(HOG_DIM, None)), ("HOG only", slice(0, HOG_DIM)), ("HOG + colour", slice(None))]:
    for C in [0.003, 0.01, 0.03]:
        clf = LogisticRegression(C=C, max_iter=3000, random_state=RANDOM_STATE).fit(Xtr_s[:, sl], y_train)
        ablations.append({"features": f"{name}, no PCA, C={C}", "dim": Xtr_s[:, sl].shape[1],
                          "val_accuracy": accuracy_score(y_val, clf.predict(Xval_s[:, sl]))})
ablation_results = pd.DataFrame(ablations).sort_values("val_accuracy", ascending=False)
ablation_results.round(4).to_string(index=False)

# %% [markdown]
# ## 5. Dimensionality reduction: number of PCA components
#
# PCA is fitted on the training features only. We test a few component counts with a fixed Logistic Regression and
# keep the best, knowing that the differences at the top of the table are inside the noise band.

# %%
pca_grid = [50, 100, 150, 200, 300]
pca_rows = []
for n in pca_grid:
    pca = PCA(n_components=n, random_state=RANDOM_STATE).fit(Xtr_s)
    clf = LogisticRegression(max_iter=3000, random_state=RANDOM_STATE).fit(pca.transform(Xtr_s), y_train)
    acc = accuracy_score(y_val, clf.predict(pca.transform(Xval_s)))
    pca_rows.append({"n_components": n, "explained_variance": pca.explained_variance_ratio_.sum(), "val_accuracy": acc})
    print(f"  n_components={n:>3}  explained variance={pca.explained_variance_ratio_.sum():.3f}  validation accuracy={acc:.4f}")

pca_results = pd.DataFrame(pca_rows)
best_n = int(pca_results.sort_values("val_accuracy", ascending=False).iloc[0]["n_components"])
print("\nchosen n_components =", best_n)
print("no-PCA Logistic Regression for comparison:",
      round(float(ablation_results.iloc[0]["val_accuracy"]), 4), "with", ablation_results.iloc[0]["features"])

# %%
plt.figure(figsize=(7, 4))
plt.plot(pca_results["n_components"], pca_results["val_accuracy"], marker="o")
plt.xlabel("PCA components")
plt.ylabel("validation accuracy")
plt.title("PCA component count chosen on the validation set")
plt.tight_layout()
plt.show()

pca = PCA(n_components=best_n, random_state=RANDOM_STATE).fit(Xtr_s)
Xtr_p, Xval_p, Xte_p = pca.transform(Xtr_s), pca.transform(Xval_s), pca.transform(Xte_s)
print("feature dimensions after PCA:", Xtr_p.shape[1])

# %% [markdown]
# ## 6. Model 1 - Logistic Regression: tuning C on the validation set
#
# `C` is the inverse regularisation strength. The grid reaches down to 0.001 because the previous run's optimum sat
# at the edge of a coarser grid.

# %%
c_grid = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
lr_rows = []
for C in c_grid:
    clf = LogisticRegression(C=C, max_iter=3000, random_state=RANDOM_STATE).fit(Xtr_p, y_train)
    lr_rows.append({"C": C, "val_accuracy": accuracy_score(y_val, clf.predict(Xval_p))})
    print(f"  C={C:<7} validation accuracy={lr_rows[-1]['val_accuracy']:.4f}")

lr_results = pd.DataFrame(lr_rows)
best_C = float(lr_results.sort_values("val_accuracy", ascending=False).iloc[0]["C"])
print("\nchosen C =", best_C)
print("accuracy range across the whole C grid:", lr_results["val_accuracy"].min(), "-", lr_results["val_accuracy"].max())

# %% [markdown]
# ## 7. Model 2 - KNN Classifier: tuning k and the weighting on the validation set

# %%
knn_rows = []
for k in [1, 3, 5, 7, 11, 15, 25, 35]:
    for weights in ["uniform", "distance"]:
        clf = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1).fit(Xtr_p, y_train)
        knn_rows.append({"k": k, "weights": weights, "val_accuracy": accuracy_score(y_val, clf.predict(Xval_p))})

knn_results = pd.DataFrame(knn_rows).sort_values("val_accuracy", ascending=False).reset_index(drop=True)
print(knn_results.head(8).to_string(index=False))
best_k = int(knn_results.iloc[0]["k"])
best_w = knn_results.iloc[0]["weights"]
print(f"\nchosen k = {best_k}, weights = '{best_w}'")

# %%
plt.figure(figsize=(7.5, 4))
for w, g in knn_results.groupby("weights"):
    plt.plot(g["k"], g["val_accuracy"], marker="o", label=f"weights={w}")
plt.xlabel("k")
plt.ylabel("validation accuracy")
plt.title("KNN: validation accuracy against k")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Final evaluation on the test set (one pass)
#
# The chosen hyperparameters are frozen and each model is scored once on the 225 test images.

# %%
def evaluate(name, y_true, y_pred, labels_order):
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    acc = accuracy_score(y_true, y_pred)
    print(f"\n===== {name} - test accuracy {acc:.4f} =====")
    print(pd.DataFrame(cm, index=[f"true {l}" for l in labels_order],
                       columns=[f"pred {l}" for l in labels_order]).to_string())
    print()
    print(classification_report(y_true, y_pred, labels=labels_order, digits=4, zero_division=0))
    return acc, cm

labels_order = sorted(set(y))

lr_final = LogisticRegression(C=best_C, max_iter=3000, random_state=RANDOM_STATE).fit(Xtr_p, y_train)
knn_final = KNeighborsClassifier(n_neighbors=best_k, weights=best_w, n_jobs=-1).fit(Xtr_p, y_train)

lr_test_pred = lr_final.predict(Xte_p)
knn_test_pred = knn_final.predict(Xte_p)
lr_acc, lr_cm = evaluate("Logistic Regression", y_test, lr_test_pred, labels_order)
knn_acc, knn_cm = evaluate(f"KNN (k={best_k}, {best_w})", y_test, knn_test_pred, labels_order)

print("training accuracy (to separate underfitting from overfitting):",
      {"Logistic Regression": round(accuracy_score(y_train, lr_final.predict(Xtr_p)), 3),
       "KNN": round(accuracy_score(y_train, knn_final.predict(Xtr_p)), 3)})

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, cm, acc) in zip(axes, [("Logistic Regression", lr_cm, lr_acc), (f"KNN (k={best_k})", knn_cm, knn_acc)]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels_order,
                yticklabels=labels_order, ax=ax)
    ax.set_title(f"{name}\ntest accuracy = {acc:.3f}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
fig.tight_layout()
plt.savefig(f"{SHOT_DIR}/part_b_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()

# %%
print("what each model predicts on the 225 test images:")
print(pd.DataFrame({"Logistic Regression": pd.Series(lr_test_pred).value_counts(),
                    f"KNN (k={best_k})": pd.Series(knn_test_pred).value_counts()}).fillna(0).astype(int).to_string())

# %% [markdown]
# ## 9. K-Means clustering (unsupervised) with a supervised naming step
#
# K-Means groups the training images into 5 clusters using only the features. The labels enter afterwards, in one
# separate step: each cluster is named by the most frequent true label among its **training** images, and that name is
# applied to the test images in the cluster. So this is a hybrid - unsupervised grouping, supervised naming - and the
# mapping can be many-to-one, which means some classes can never be predicted.
#
# The silhouette score is computed on the data the clustering was fitted on (the training features with the cluster
# labels K-Means assigned), which is the standard definition. Because it never sees `y`, it says nothing about class
# separation; ARI and NMI do see `y` and are reported for the test set.

# %%
kmeans = KMeans(n_clusters=len(labels_order), random_state=RANDOM_STATE, n_init=10).fit(Xtr_p)
train_clusters = kmeans.labels_

mapping = {}
for c in range(len(labels_order)):
    members = y_train[train_clusters == c]
    mapping[c] = pd.Series(members).value_counts().idxmax() if len(members) else labels_order[0]
print("cluster -> majority training label:")
for c, lab in mapping.items():
    n = int((train_clusters == c).sum())
    share = (y_train[train_clusters == c] == lab).mean() if n else 0.0
    print(f"  cluster {c}: {lab:<22} ({n:>4} training images, {share:.1%} of them are {lab})")

sil_train = silhouette_score(Xtr_p, train_clusters)
test_clusters = kmeans.predict(Xte_p)
km_pred = np.array([mapping[c] for c in test_clusters])
km_acc, km_cm = evaluate("K-Means (cluster -> majority label)", y_test, km_pred, labels_order)

ari = adjusted_rand_score(y_test, test_clusters)
nmi = normalized_mutual_info_score(y_test, test_clusters)
print(f"silhouette on the training data (fit data): {sil_train:.4f}")
print(f"ARI on the test set: {ari:.4f}")
print(f"NMI on the test set: {nmi:.4f}")

# %% [markdown]
# ## 10. The four models side by side

# %%
summary = pd.DataFrame([
    {"model": "majority class baseline", "type": "baseline", "test_accuracy": accuracy_score(y_test, np.full_like(y_test, pd.Series(y_train).mode()[0]))},
    {"model": "Logistic Regression", "type": "supervised", "test_accuracy": lr_acc},
    {"model": f"KNN (k={best_k}, {best_w})", "type": "supervised", "test_accuracy": knn_acc},
    {"model": "K-Means + majority naming", "type": "unsupervised + naming", "test_accuracy": km_acc},
])
summary["silhouette_train"] = [np.nan, np.nan, np.nan, sil_train]
summary["ARI_test"] = [np.nan, np.nan, np.nan, ari]
summary.round(4)

# %%
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(km_cm, annot=True, fmt="d", cmap="Greens", cbar=False, xticklabels=labels_order,
            yticklabels=labels_order, ax=ax)
ax.set_title(f"K-Means with cluster-to-label mapping\ntest accuracy = {km_acc:.3f}")
ax.set_xlabel("predicted (mapped)")
ax.set_ylabel("actual")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
fig.tight_layout()
plt.savefig(f"{SHOT_DIR}/part_b_kmeans_confusion.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. Save the models for the GUI
#
# Each saved object is a pipeline (`StandardScaler -> PCA -> classifier`), so the GUI only has to extract the same
# 1,812 features from an uploaded image and call `predict()`. The final models were fitted on the training rows only;
# they are not refitted on train+validation after tuning.

# %%
joblib.dump(Pipeline([("scaler", scaler), ("pca", pca), ("model", lr_final)]),
            f"{MODEL_DIR}/part_b_logistic_regression.joblib")
joblib.dump(Pipeline([("scaler", scaler), ("pca", pca), ("model", knn_final)]),
            f"{MODEL_DIR}/part_b_knn.joblib")
joblib.dump({"kmeans": kmeans, "scaler": scaler, "pca": pca, "mapping": mapping},
            f"{MODEL_DIR}/part_b_kmeans.joblib")

metadata = {
    "classes": labels_order,
    "image_size": list(IMAGE_SIZE),
    "feature_dim": int(X.shape[1]),
    "pca_components": int(best_n),
    "best_C": best_C,
    "best_knn": {"k": best_k, "weights": best_w},
    "test_accuracy": {"logistic_regression": float(lr_acc), "knn": float(knn_acc), "kmeans_mapped": float(km_acc),
                      "majority_baseline": float(summary.iloc[0]["test_accuracy"])},
    "silhouette_train": float(sil_train),
    "ari_test": float(ari),
    "nmi_test": float(nmi),
    "cluster_mapping": {str(k): v for k, v in mapping.items()},
    "split_sizes": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
    "n_images": int(len(y)),
    "ablations": ablation_results.round(4).to_dict(orient="records"),
}
with open(f"{MODEL_DIR}/part_b_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps({k: metadata[k] for k in ["test_accuracy", "silhouette_train", "ari_test", "nmi_test"]}, indent=2))

# %% [markdown]
# ## 12. What the numbers say
#
# Against a majority-class baseline of 0.20, Logistic Regression reaches 0.333, K-Means with majority naming 0.329 and
# KNN 0.244. On 225 test images one standard error is about 3 points, so the first two are indistinguishable and the
# honest statement is that none of the three separates these five classes well.
#
# The ablations in section 4 show where that comes from. Colour histograms alone score 0.338, HOG alone 0.29 and the
# two together 0.31, so adding shape information did not help, and everything sits 10-15 points above a 0.20 baseline.
# Squeezing an 800x600 frame into 128x128 also throws away the lesion detail these classes are defined by. A
# convolutional network, which learns its own filters at full resolution, is the right tool for this data; the point of
# this part is the pipeline and the honest comparison. The chosen C (0.003) sits near the bottom of its grid and the
# accuracy across the whole grid moves by under two points, so the tuning itself is weak evidence of anything.
#
# The confusion matrices show the failure mode rather than a ranking: KNN predicts Mosaic Disease for 122 of the 225 test
# images, and Logistic Regression spreads its errors across every pair, with Mosaic Disease recalled best (17 of 45) and
# Green Mottle worst (13 of 45, of which 18 go to Mosaic, 6 to Brown Streak and 6 to Healthy). Training accuracy is 1.0
# for both models, so this is not underfitting: the features memorise the training images and do not transfer.
#
# K-Means ends with three of its five clusters named Brown Streak Disease, so Green Mottle and Healthy can never be
# predicted and their F1 is 0. The silhouette of 0.042 on the fit data says the clusters overlap heavily in this feature
# space, and an ARI of 0.046 and NMI of 0.097 say the clusters barely agree with the classes - the same weakness the
# supervised models show, not a separate failure of being unsupervised.
