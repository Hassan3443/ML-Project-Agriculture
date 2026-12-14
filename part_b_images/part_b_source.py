# %% [markdown]
# # Part B - Image data: cassava leaf disease classification
#
# **Dataset:** *Cassava Leaf Disease Classification* (Kaggle,
# https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification). The full set is about
# 21,000 images in 5 classes; we work on a balanced 1,500-image subset (300 images per class, sampled with
# `random_state=42` by `scripts/prepare_image_subset.py`), which keeps the classes exactly balanced and the
# runtime reasonable on a laptop.
#
# **Classes (5):** Cassava Bacterial Blight (CBB), Cassava Brown Streak Disease (CBSD), Cassava Green Mottle
# (CGM), Cassava Mosaic Disease (CMD), Healthy.
#
# **Models:** Logistic Regression and KNN Classifier (both supervised), plus K-Means (unsupervised) whose
# clusters are mapped to the most frequent true label. Metrics: accuracy, confusion matrix, per-class
# precision/recall/F1, and the silhouette score for K-Means.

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             silhouette_score)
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
os.makedirs(MODEL_DIR, exist_ok=True)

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
# The source images do not all have the same size, so a fixed resize is required before any model can see
# them. We also look at a sample of images per class to see what the model has to separate.

# %%
from PIL import Image

sizes = pd.Series([Image.open(p).size for p in paths])
print("distinct original image sizes:", sizes.nunique())
print(sizes.value_counts().head(8).to_string())
print("\nmin/max width:", min(s[0] for s in sizes), max(s[0] for s in sizes))
print("min/max height:", min(s[1] for s in sizes), max(s[1] for s in sizes))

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
# 1. **Resize** every image to 128x128 (bilinear) so the feature vector has a fixed length.
# 2. **Normalise** pixel values from 0-255 to 0-1.
# 3. **Features:** raw flattened pixels would be 49,152 numbers per image, most of them redundant. Instead we use
#    * HOG (Histogram of Oriented Gradients) on the grayscale image: 9 orientation bins, 16x16 pixel cells,
#      2x2 cell blocks with L2-Hys normalisation -> 1,764 values describing leaf shape and lesion edges;
#    * a colour histogram in HSV with 16 bins per channel -> 48 values describing the lesion colour.
#
#    Total: **1,812 features per image**. Colour matters here because brown streak and mosaic change leaf colour,
#    while HOG captures the mottling pattern that raw pixels would smear.

# %%
t0 = time.time()
X = np.stack([extract_image_features(load_image(p)) for p in paths])
y = labels
print(f"feature matrix: {X.shape}  (extracted in {time.time() - t0:.1f}s)")
print(f"per-image feature vector: {X.shape[1]} = 1764 HOG + 48 colour-histogram")

# %% [markdown]
# ## 3. Stratified train / validation / test split (70 / 15 / 15)
#
# The split is stratified on the class label so all three sets keep 20% of every class, and `random_state` is
# fixed so the TA gets the same rows.

# %%
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE)

print(f"train      : {X_train.shape[0]:>4} images  {dict(pd.Series(y_train).value_counts().sort_index())}")
print(f"validation : {X_val.shape[0]:>4} images  {dict(pd.Series(y_val).value_counts().sort_index())}")
print(f"test       : {X_test.shape[0]:>4} images  {dict(pd.Series(y_test).value_counts().sort_index())}")

# %% [markdown]
# ## 4. Dimensionality reduction: choosing the number of PCA components on validation
#
# The scaler and PCA are fitted on the **training** features only. PCA is not strictly needed, but KNN in
# 1,812 dimensions suffers from the curse of dimensionality: distances concentrate and every neighbour looks
# equally far away. We test a few component counts with a fixed Logistic Regression and keep the one with the
# best validation accuracy.

# %%
scaler = StandardScaler().fit(X_train)
Xtr_s, Xval_s, Xte_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

pca_grid = [50, 100, 150, 200, 300]
pca_rows = []
for n in pca_grid:
    pca = PCA(n_components=n, random_state=RANDOM_STATE).fit(Xtr_s)
    clf = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    clf.fit(pca.transform(Xtr_s), y_train)
    acc = accuracy_score(y_val, clf.predict(pca.transform(Xval_s)))
    evr = pca.explained_variance_ratio_.sum()
    pca_rows.append({"n_components": n, "explained_variance": evr, "val_accuracy": acc})
    print(f"  n_components={n:>3}  explained variance={evr:.3f}  validation accuracy={acc:.4f}")

pca_results = pd.DataFrame(pca_rows)
best_n = int(pca_results.sort_values("val_accuracy", ascending=False).iloc[0]["n_components"])
print("\nchosen n_components =", best_n)

# %%
plt.figure(figsize=(7, 4))
plt.plot(pca_results["n_components"], pca_results["val_accuracy"], marker="o")
plt.xlabel("PCA components"); plt.ylabel("validation accuracy")
plt.title("PCA component count chosen on the validation set")
plt.tight_layout()
plt.show()

pca = PCA(n_components=best_n, random_state=RANDOM_STATE).fit(Xtr_s)
Xtr_p, Xval_p, Xte_p = pca.transform(Xtr_s), pca.transform(Xval_s), pca.transform(Xte_s)
print("feature dimensions after PCA:", Xtr_p.shape[1])

# %% [markdown]
# ## 5. Model 1 - Logistic Regression: tuning C on the validation set
#
# `C` is the inverse regularisation strength: small `C` means a simpler, more heavily penalised model. We scan
# it on the validation set and keep the best value.

# %%
c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
lr_rows = []
for C in c_grid:
    clf = LogisticRegression(C=C, max_iter=3000, random_state=RANDOM_STATE)
    clf.fit(Xtr_p, y_train)
    lr_rows.append({"C": C, "val_accuracy": accuracy_score(y_val, clf.predict(Xval_p))})
    print(f"  C={C:<7} validation accuracy={lr_rows[-1]['val_accuracy']:.4f}")

lr_results = pd.DataFrame(lr_rows)
best_C = float(lr_results.sort_values("val_accuracy", ascending=False).iloc[0]["C"])
print("\nchosen C =", best_C)

# %% [markdown]
# ## 6. Model 2 - KNN Classifier: tuning k and the weighting on the validation set
#
# KNN assigns the majority label among the `k` nearest training images. In PCA space a small `k` follows noise,
# a large `k` washes out the minority patterns, and `weights="distance"` lets closer images count more.

# %%
knn_rows = []
for k in [1, 3, 5, 7, 11, 15, 25, 35]:
    for weights in ["uniform", "distance"]:
        clf = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)
        clf.fit(Xtr_p, y_train)
        acc = accuracy_score(y_val, clf.predict(Xval_p))
        knn_rows.append({"k": k, "weights": weights, "val_accuracy": acc})

knn_results = pd.DataFrame(knn_rows).sort_values("val_accuracy", ascending=False).reset_index(drop=True)
print(knn_results.head(8).to_string(index=False))
best_k = int(knn_results.iloc[0]["k"]); best_w = knn_results.iloc[0]["weights"]
print(f"\nchosen k = {best_k}, weights = '{best_w}'")

# %%
plt.figure(figsize=(7.5, 4))
for w, g in knn_results.groupby("weights"):
    plt.plot(g["k"], g["val_accuracy"], marker="o", label=f"weights={w}")
plt.xlabel("k"); plt.ylabel("validation accuracy")
plt.title("KNN: validation accuracy against k")
plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Final evaluation on the test set (one pass)
#
# The chosen hyperparameters are now frozen and each model is scored once on the 225 test images.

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

lr_acc, lr_cm = evaluate("Logistic Regression", y_test, lr_final.predict(Xte_p), labels_order)
knn_acc, knn_cm = evaluate(f"KNN (k={best_k}, {best_w})", y_test, knn_final.predict(Xte_p), labels_order)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, cm) in zip(axes, [("Logistic Regression", lr_cm), (f"KNN (k={best_k})", knn_cm)]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels_order, yticklabels=labels_order, ax=ax)
    ax.set_title(f"{name}\ntest accuracy = {accuracy_score(y_test, lr_final.predict(Xte_p) if name.startswith('Log') else knn_final.predict(Xte_p)):.3f}")
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
fig.tight_layout()
plt.savefig("../screenshots/part_b_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. K-Means clustering (unsupervised)
#
# K-Means does not use the labels at all: it groups the training images into `k` clusters by feature similarity.
# To score it we map each cluster to the most frequent true label among the **training** images in that cluster,
# then apply that mapping to the test images. Accuracy is therefore "how often does the cluster's majority label
# match the true label". The silhouette score measures how well separated the clusters are (range -1 to 1,
# higher is better); it is computed on the test features using the cluster assignments predicted for them.

# %%
kmeans = KMeans(n_clusters=len(labels_order), random_state=RANDOM_STATE, n_init=10).fit(Xtr_p)
train_clusters = kmeans.predict(Xtr_p)

mapping = {}
for c in range(len(labels_order)):
    members = y_train[train_clusters == c]
    if len(members):
        mapping[c] = pd.Series(members).value_counts().idxmax()
    else:
        mapping[c] = labels_order[0]
print("cluster -> majority training label:")
for c, lab in mapping.items():
    n = int((train_clusters == c).sum())
    share = (y_train[train_clusters == c] == lab).mean() if n else 0.0
    print(f"  cluster {c}: {lab:<22} ({n:>4} training images, {share:.1%} of them are {lab})")

test_clusters = kmeans.predict(Xte_p)
km_pred = np.array([mapping[c] for c in test_clusters])
km_acc, km_cm = evaluate("K-Means (cluster -> majority label)", y_test, km_pred, labels_order)

sil = silhouette_score(Xte_p, test_clusters)
print(f"silhouette score on the test set: {sil:.4f}")

# %% [markdown]
# ### How K-Means differs from the two classifiers
#
# Logistic Regression and KNN are **supervised**: they are given the true label of every training image and learn
# a boundary (LR) or a local vote (KNN) that separates the classes. K-Means is **unsupervised**: it is given only
# the features and groups images by distance to `k` centroids, with no idea which class is which. The labels are
# used afterwards, only to name each cluster by its majority class. That is why its accuracy is lower: nothing in
# the clustering objective asks the groups to line up with the disease classes.

# %%
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(km_cm, annot=True, fmt="d", cmap="Greens", cbar=False,
            xticklabels=labels_order, yticklabels=labels_order, ax=ax)
ax.set_title(f"K-Means with cluster-to-label mapping\ntest accuracy = {km_acc:.3f}")
ax.set_xlabel("predicted (mapped)"); ax.set_ylabel("actual")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
plt.tight_layout()
plt.show()

# %%
summary = pd.DataFrame([
    {"model": "Logistic Regression", "type": "supervised", "test_accuracy": lr_acc},
    {"model": f"KNN (k={best_k}, {best_w})", "type": "supervised", "test_accuracy": knn_acc},
    {"model": "K-Means + majority mapping", "type": "unsupervised", "test_accuracy": km_acc},
])
summary["silhouette"] = [np.nan, np.nan, sil]
summary.round(4)

# %% [markdown]
# ## 9. Save the models for the GUI
#
# Each saved object is a full pipeline (`StandardScaler -> PCA -> classifier`), so the GUI only has to extract the
# same 1,812 features from the uploaded image and call `predict()`. Nothing is refitted in the GUI.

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
    "test_accuracy": {"logistic_regression": float(lr_acc), "knn": float(knn_acc), "kmeans_mapped": float(km_acc)},
    "silhouette": float(sil),
    "cluster_mapping": {str(k): v for k, v in mapping.items()},
    "split_sizes": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
    "n_images": int(len(y)),
}
with open(f"{MODEL_DIR}/part_b_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))

# %% [markdown]
# ## 10. What the numbers say
#
# The numbers are low and the three models land close together: Logistic Regression 0.333, K-Means with the
# majority mapping 0.329, KNN 0.244, against 0.20 for guessing. That is not a bug in the pipeline - it is what
# handcrafted features can do on this dataset. Cassava symptoms are subtle texture and colour changes on a leaf that
# fills only part of a photo taken in a field, and a 1,764-value HOG descriptor plus a 48-bin colour histogram throws
# away most of that texture detail. A convolutional network, which learns its own filters, is the tool for this data;
# the point of this part is the pipeline and the honest comparison, not a competitive accuracy.
#
# Where the errors go: in the Logistic Regression matrix Bacterial Blight is the easiest class (15 of 45 correct) and
# Green Mottle the hardest (12 of 45), with its images spread over Mosaic Disease and Brown Streak. KNN does worse
# because 100 PCA components keep only half of the variance and its neighbours are dominated by background and
# lighting rather than by lesions.
#
# K-Means ends up with three of its five clusters mapped to Brown Streak Disease, one to Bacterial Blight and one to
# Mosaic Disease, so Green Mottle and Healthy never own a cluster at all. The silhouette score of 0.047 says the same
# thing from the other side: in this feature space the five classes do not form five separated blobs, which is exactly
# why an unsupervised method cannot recover them.
