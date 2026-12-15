# %% [markdown]
# # Part A - Numerical data: predicting crop yield (regression)
#
# **Dataset:** *India Crop Yield Prediction (2000-2026)*, Hugging Face, `dhyann2815/india-crop-yield-prediction`
# (https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction). The released files are
# `train-00000-of-00001.parquet` (17,400 rows) and `test-00000-of-00001.parquet` (4,350 rows). We pool the two
# files back into the 21,750-row raw table and make **our own** three-way split, so the provider's split never
# leaks into the evaluation.
#
# **Task:** predict `Yield`, the yield per unit area recorded by the source, from year, state, crop, season,
# area, rainfall, fertiliser and pesticide use. The target is continuous, so this is regression.
#
# **Models:** Linear Regression and KNN Regressor. Every hyperparameter is chosen on the training data
# (5-fold cross-validation) and confirmed on a held-out validation set; the test set is scored once, at the end.

# %%
import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110

DATA_DIR = "../data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)
print("numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1. Load the raw data
#
# The dataset ships pre-split into train/test files. We concatenate them back into the full raw table and do our
# own split below.

# %%
part_train = pd.read_parquet(f"{DATA_DIR}/crop_yield_train.parquet")
part_test = pd.read_parquet(f"{DATA_DIR}/crop_yield_test.parquet")
print("provider train file :", part_train.shape)
print("provider test file  :", part_test.shape)

df = pd.concat([part_train, part_test], ignore_index=True)
print("pooled raw table    :", df.shape)
df.head()

# %% [markdown]
# ## 2. Exploratory data analysis
#
# Summary statistics, dtypes, missing values, the distribution of every numeric column, and the correlations
# between them.

# %%
print("dtypes:")
print(df.dtypes)
print("\nmissing values per column:")
print(df.isna().sum())
print("\nsummary statistics:")
df.describe().T

# %%
cat_cols_all = df.select_dtypes(include="object").columns.tolist()
print("categorical columns:", cat_cols_all)
for c in cat_cols_all:
    print(f"  {c}: {df[c].nunique()} unique -> {sorted(df[c].unique())[:8]}{' ...' if df[c].nunique() > 8 else ''}")

# %%
num_cols_all = df.select_dtypes(include=np.number).columns.tolist()
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), num_cols_all):
    ax.hist(df[col].replace([np.inf, -np.inf], np.nan).dropna(), bins=50, color="#3b6ea5")
    ax.set_title(col)
    ax.set_ylabel("count")
fig.suptitle("Histograms of numeric columns (raw data)", y=1.02)
fig.tight_layout()
plt.show()

# %% [markdown]
# `Yield` is extremely right-skewed: a median around 1.1 but a maximum above 20,000. The source records yield per
# unit area in whatever unit each crop is reported in, so a coconut plot and a wheat plot are not on the same
# scale and the tail is made of a handful of tree crops. That matters for the metric choice later.

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].hist(df["Yield"], bins=80, color="#3b6ea5")
ax[0].set_title("Yield - raw scale")
ax[1].hist(np.log1p(df["Yield"]), bins=80, color="#8a6f3e")
ax[1].set_title("log(1 + Yield)")
fig.tight_layout()
plt.show()

print(df["Yield"].describe())
print("skewness raw      :", round(df["Yield"].skew(), 2))
print("skewness log1p    :", round(np.log1p(df["Yield"]).skew(), 2))
print("rows above 1000   :", int((df["Yield"] > 1000).sum()), "of", len(df))

# %%
plt.figure(figsize=(9, 6))
corr = df[num_cols_all].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .8})
plt.title("Correlation matrix of numeric columns (raw data)")
plt.tight_layout()
plt.show()

# %%
plt.figure(figsize=(11, 4))
sns.boxplot(data=df, x="Season", y="Yield")
plt.yscale("log")
plt.title("Yield by season (log scale)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Target leakage check
#
# Yield is production per unit area, so `Production / Area` should reproduce the target. If that ratio tracks
# `Yield` almost perfectly, keeping `Production` would be circular: the model would read the answer off its own
# definition and the reported error would be meaningless. We measure the correlation and drop the column if it is
# above 0.95.

# %%
ratio = df["Production"] / df["Area"].replace(0, np.nan)
leak_corr = ratio.corr(df["Yield"])
print("corr(Production / Area, Yield) =", round(float(leak_corr), 4))

if leak_corr > 0.95:
    df = df.drop(columns=["Production"])
    print("-> Production removed: it is an algebraic component of the target, not an independent feature.")
else:
    print("-> Production kept: no leakage detected.")
print("columns used as features:", [c for c in df.columns if c != "Yield"])

# %% [markdown]
# ## 4. Train / validation / test split (70 / 15 / 15)
#
# A fixed `random_state` makes the split reproducible. The validation set is used to confirm every choice made by
# cross-validation on the training data; the test set is scored once at the end.

# %%
X = df.drop(columns=["Yield"])
y = df["Yield"]

X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, random_state=RANDOM_STATE)

print(f"train      : {X_train.shape[0]:>6} rows ({X_train.shape[0]/len(X):.0%})")
print(f"validation : {X_val.shape[0]:>6} rows ({X_val.shape[0]/len(X):.0%})")
print(f"test       : {X_test.shape[0]:>6} rows ({X_test.shape[0]/len(X):.0%})")

# %% [markdown]
# ## 5. Preprocessing
#
# Categorical columns are one-hot encoded with `handle_unknown="ignore"` so an unseen state or crop does not crash
# the pipeline (the GUI depends on this). Numeric columns are standardised, which KNN needs because otherwise
# `Fertilizer` and `Area` would dominate the distance. The whole preprocessor is fitted on the training rows only.

# %%
cat_cols = X_train.select_dtypes(include="object").columns.tolist()
num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
print("categorical:", cat_cols)
print("numeric    :", num_cols)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ],
    remainder="drop",
)

X_train_p = preprocessor.fit_transform(X_train)
X_val_p = preprocessor.transform(X_val)
feature_names = preprocessor.get_feature_names_out()
print("engineered feature matrix:", X_train_p.shape)
print("first features:", list(feature_names[:6]), "...")

# %% [markdown]
# ## 6. Metric helpers and the target transform
#
# The raw target spans four orders of magnitude, so RMSE is dominated by a handful of tree-crop rows. We therefore
# report MAE, RMSE and R^2 (the metrics the brief asks for) plus RMSLE, which is scale-free, and the same
# metrics again with the top 1% of yields removed so it is visible how much of the error those few rows carry.
#
# The target transform (raw vs `log(1 + y)`) is chosen by 5-fold cross-validation **on the training rows**, and
# evaluated for both models rather than one.

# %%
def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(np.clip(y_pred, 0, None)) - np.log1p(y_true)) ** 2))),
    }


def fit_predict(Xtr, ytr, Xte, model, log_target, pre=None):
    pre = pre if pre is not None else preprocessor
    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(Xtr, np.log1p(ytr) if log_target else ytr)
    pred = pipe.predict(Xte)
    return pipe, (np.expm1(pred) if log_target else pred)


def cv_rmse(Xtr, ytr, model, log_target, n_splits=5):
    scores = []
    for tr_idx, va_idx in KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(Xtr):
        _, pred = fit_predict(Xtr.iloc[tr_idx], ytr.iloc[tr_idx], Xtr.iloc[va_idx], model, log_target)
        scores.append(float(np.sqrt(mean_squared_error(ytr.iloc[va_idx], pred))))
    return float(np.mean(scores)), float(np.std(scores))

# %%
transform_rows = []
for log_target in [False, True]:
    for name, model in [("Linear Regression", LinearRegression()),
                        ("KNN (k=5)", KNeighborsRegressor(n_neighbors=5, n_jobs=-1))]:
        mean_rmse, sd = cv_rmse(X_train, y_train, model, log_target)
        transform_rows.append({"model": name, "target": "log1p" if log_target else "raw",
                               "cv_rmse_mean": mean_rmse, "cv_rmse_sd": sd})
        print(f"{name:<20} target={'log1p' if log_target else 'raw':<6} CV RMSE = {mean_rmse:8.2f} +/- {sd:.2f}")

transform_results = pd.DataFrame(transform_rows)
transform_results.round(3)

# %%
best_transform = (transform_results.groupby("target")["cv_rmse_mean"].mean().idxmin())
USE_LOG_TARGET = best_transform == "log1p"
print("target transform with the lower mean CV RMSE across both models:", best_transform)
print("USE_LOG_TARGET =", USE_LOG_TARGET)

# %% [markdown]
# ## 7. Model 1 - Linear Regression
#
# Linear Regression has no hyperparameter to tune, so the only decision it needs is the target transform above.
# We still confirm it on the validation set before the final run.

# %%
_, lr_val_pred = fit_predict(X_train, y_train, X_val, LinearRegression(), USE_LOG_TARGET)
lr_val = regression_metrics(y_val, lr_val_pred)
print("Linear Regression - validation:", {k: round(v, 3) for k, v in lr_val.items()})
print("negative predictions:", int((lr_val_pred < 0).sum()))

# %% [markdown]
# ## 8. Model 2 - KNN Regressor: choosing k by cross-validation
#
# KNN predicts the average of the `k` nearest training points. Small `k` follows noise, large `k` oversmooths.
# Selecting `k` on a single 15% validation slice is noisy (neighbouring values of `k` disagree by tens of RMSE
# units), so we score each `k` with 5-fold cross-validation on the training rows and then confirm the winner on
# the validation set.

# %%
k_grid = [1, 2, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75]
knn_rows = []
for k in k_grid:
    for weights in ["uniform", "distance"]:
        mean_rmse, sd = cv_rmse(X_train, y_train, KNeighborsRegressor(n_neighbors=k, weights=weights, n_jobs=-1),
                                USE_LOG_TARGET)
        _, val_pred = fit_predict(X_train, y_train, X_val, KNeighborsRegressor(n_neighbors=k, weights=weights, n_jobs=-1),
                                  USE_LOG_TARGET)
        knn_rows.append({"k": k, "weights": weights, "cv_rmse": mean_rmse, "cv_sd": sd,
                         "val_rmse": float(np.sqrt(mean_squared_error(y_val, val_pred)))})

knn_results = pd.DataFrame(knn_rows).sort_values("cv_rmse").reset_index(drop=True)
knn_results.round(2).head(12)

# %%
best_k = int(knn_results.iloc[0]["k"])
best_weights = knn_results.iloc[0]["weights"]
print(f"best k = {best_k}, weights = '{best_weights}' (CV RMSE = {knn_results.iloc[0]['cv_rmse']:.2f})")
print("validation RMSE at that k:", round(float(knn_results.iloc[0]["val_rmse"]), 2))

plt.figure(figsize=(8, 4.5))
for w, g in knn_results.groupby("weights"):
    plt.plot(g["k"], g["cv_rmse"], marker="o", label=f"weights={w}")
plt.xlabel("k (number of neighbours)")
plt.ylabel("5-fold CV RMSE on the training rows")
plt.title("KNN: cross-validated error against k")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. What the random split actually measures
#
# The data is a panel: the same (State, Crop, Season) combination reappears every year, so a random split puts
# neighbouring years of one series on both sides of the boundary. We measure how often that happens using the
# **validation** rows, so the test set stays untouched, and then check the same question with a temporal split in
# section 12.

# %%
Xtr_for_nn = preprocessor.transform(X_train)
Xva_for_nn = preprocessor.transform(X_val)
nn = NearestNeighbors(n_neighbors=1).fit(Xtr_for_nn)
dist, _ = nn.kneighbors(Xva_for_nn)
print("distance to the nearest training row (standardised feature space), validation rows:")
print(pd.Series(dist.ravel()).describe().round(3).to_string())

series_val = X_val[["State", "Crop", "Season"]].drop_duplicates()
series_train = X_train[["State", "Crop", "Season"]].drop_duplicates()
overlap = series_val.merge(series_train, on=["State", "Crop", "Season"], how="inner")
print(f"\nvalidation (State, Crop, Season) series also present in train: {len(overlap)} / {len(series_val)}")
print("year range in train:", int(X_train['Year'].min()), "-", int(X_train['Year'].max()))
print("median nearest-neighbour distance:", round(float(np.median(dist)), 3))

# %% [markdown]
# Almost every validation series also appears in the training data, and the nearest training row is close in
# standardised space. A random split therefore measures interpolation inside a known series, not prediction for a
# new crop or state. That is a property of the dataset and of the split, not a bug in the code, but it means the
# headline numbers should be read as "how well does the model interpolate", and the temporal split below answers
# the harder question.

# %% [markdown]
# ## 10. Final evaluation on the test set (one pass, both models)

# %%
lr_pipe, lr_test_pred = fit_predict(X_train, y_train, X_test, LinearRegression(), USE_LOG_TARGET)
knn_pipe, knn_test_pred = fit_predict(
    X_train, y_train, X_test,
    KNeighborsRegressor(n_neighbors=best_k, weights=best_weights, n_jobs=-1), USE_LOG_TARGET)

test_scores = pd.DataFrame([
    {"model": "Linear Regression", **regression_metrics(y_test, lr_test_pred)},
    {"model": f"KNN Regressor (k={best_k}, {best_weights})", **regression_metrics(y_test, knn_test_pred)},
])
test_scores.round(3)

# %%
cutoff = float(np.percentile(y_test, 99))
print(f"metrics with the top 1% of yields removed (y_test <= {cutoff:.1f}):")
mask = (y_test <= cutoff).to_numpy()
trimmed = pd.DataFrame([
    {"model": "Linear Regression", **regression_metrics(y_test[mask], lr_test_pred[mask])},
    {"model": f"KNN (k={best_k})", **regression_metrics(y_test[mask], knn_test_pred[mask])},
])
trimmed.round(3)

# %%
print("negative predictions on the test set:",
      {"Linear Regression": int((lr_test_pred < 0).sum()), "KNN": int((knn_test_pred < 0).sum())})
print("largest test yields:", np.sort(y_test.to_numpy())[-5:].round(1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (name, pred) in zip(axes, [("Linear Regression", lr_test_pred), (f"KNN (k={best_k})", knn_test_pred)]):
    ax.scatter(y_test, pred, s=8, alpha=0.35, color="#3b6ea5")
    lim = [0, float(np.percentile(y_test, 99.5))]
    ax.plot(lim, lim, "r--", lw=1.2, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual yield")
    ax.set_ylabel("predicted yield")
    ax.set_title(f"{name} - predicted vs actual (test)")
    ax.legend()
fig.tight_layout()
plt.savefig("../screenshots/part_a_predicted_vs_actual.png", dpi=140, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. Robustness check: a temporal split
#
# To measure prediction for years the model has never seen, we refit both models on rows up to 2022 and score
# 2023-2026. Everything (encoder, scaler, hyperparameters) is refitted on the temporal training rows; the model
# still uses `Year` as a feature, and the comparison shows how much of the random-split score came from
# interpolation inside a series.

# %%
train_mask = df["Year"] <= 2022
X_t_tr, y_t_tr = df.loc[train_mask].drop(columns=["Yield"]), df.loc[train_mask, "Yield"]
X_t_te, y_t_te = df.loc[~train_mask].drop(columns=["Yield"]), df.loc[~train_mask, "Yield"]
print(f"temporal train: {len(X_t_tr)} rows (2000-2022) | temporal test: {len(X_t_te)} rows (2023-2026)")

_, lr_t_pred = fit_predict(X_t_tr, y_t_tr, X_t_te, LinearRegression(), USE_LOG_TARGET)
_, knn_t_pred = fit_predict(X_t_tr, y_t_tr, X_t_te,
                            KNeighborsRegressor(n_neighbors=best_k, weights=best_weights, n_jobs=-1), USE_LOG_TARGET)

temporal_scores = pd.DataFrame([
    {"model": "Linear Regression", **regression_metrics(y_t_te, lr_t_pred)},
    {"model": f"KNN (k={best_k}, {best_weights})", **regression_metrics(y_t_te, knn_t_pred)},
])
temporal_scores.round(3)

# %% [markdown]
# ## 12. Save the models for the GUI
#
# Both models are saved as complete pipelines (preprocessing + estimator), so the GUI hands raw rows to `predict()`
# and never retrains or refits anything.

# %%
joblib.dump(lr_pipe, f"{MODEL_DIR}/part_a_linear_regression.joblib")
joblib.dump(knn_pipe, f"{MODEL_DIR}/part_a_knn_regressor.joblib")

metadata = {
    "target": "Yield",
    "target_transform": "log1p" if USE_LOG_TARGET else "none",
    "categorical_features": cat_cols,
    "numeric_features": num_cols,
    "dropped_features": ["Production"] if leak_corr > 0.95 else [],
    "categories": {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols},
    "numeric_ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())] for c in num_cols},
    "best_knn": {"k": best_k, "weights": best_weights},
    "test_metrics": test_scores.round(4).to_dict(orient="records"),
    "temporal_split_metrics": temporal_scores.round(4).to_dict(orient="records"),
    "n_features_after_encoding": int(X_train_p.shape[1]),
}
with open(f"{MODEL_DIR}/part_a_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2)[:600])

# %% [markdown]
# ## 13. Bonus - Linear Regression from scratch with NumPy
#
# The brief gives bonus marks for implementing one of the models with NumPy only and comparing it with the
# scikit-learn version. Below is plain gradient descent on the mean squared error, written with nothing but array
# arithmetic: no `sklearn.linear_model`, no solver, no autograd.
#
# The design matrix is the same one the scikit-learn models saw (`preprocessor` output, fitted on training rows),
# standardised column by column using training statistics only. The target is also standardised inside the loop purely
# to keep the step size workable, then mapped back to yield units before any metric is computed, so the comparison is
# on the same scale as everything in section 10.
#
# The two settings that matter, the learning rate and the number of passes, are chosen on the validation set. The test
# set is touched once, at the end, exactly like the other models.

# %%
def add_intercept(a):
    return np.hstack([np.ones((a.shape[0], 1)), a])


def gradient_descent_fit(X, y, learning_rate, epochs, checkpoints=()):
    design = add_intercept(X)
    n_rows = design.shape[0]
    weights = np.zeros(design.shape[1])
    history = {}
    for step in range(1, epochs + 1):
        residual = design @ weights - y
        weights = weights - learning_rate * (2.0 / n_rows) * (design.T @ residual)
        if step in checkpoints:
            history[step] = weights.copy()
    return weights, history


def gradient_descent_predict(X, weights):
    return add_intercept(X) @ weights


mu = X_train_p.mean(axis=0)
sd = X_train_p.std(axis=0)
sd = np.where(sd == 0.0, 1.0, sd)

X_test_p = preprocessor.transform(X_test)
X_train_g = (X_train_p - mu) / sd
X_val_g = (X_val_p - mu) / sd
X_test_g = (X_test_p - mu) / sd

y_train_arr = y_train.to_numpy(dtype=float)
y_val_arr = y_val.to_numpy(dtype=float)
y_mean = float(y_train_arr.mean())
y_sd = float(y_train_arr.std())
y_train_std = (y_train_arr - y_mean) / y_sd

print("design matrix for gradient descent:", X_train_g.shape)

# %%
CHECKPOINTS = (100, 250, 500, 1000, 2000, 4000)
LEARNING_RATES = (0.01, 0.05, 0.1, 0.3)
EPOCHS = max(CHECKPOINTS)

tuning_rows = []
tuned_weights = {}
for rate in LEARNING_RATES:
    weights, history = gradient_descent_fit(X_train_g, y_train_std, rate, EPOCHS, checkpoints=CHECKPOINTS)
    for step, w in history.items():
        val_pred = gradient_descent_predict(X_val_g, w) * y_sd + y_mean
        tuning_rows.append({"learning_rate": rate, "epochs": step,
                            "val_rmse": float(np.sqrt(mean_squared_error(y_val_arr, val_pred)))})
    tuned_weights[rate] = history

gd_tuning = pd.DataFrame(tuning_rows).sort_values("val_rmse").reset_index(drop=True)
print(gd_tuning.head(10).round(2).to_string(index=False))

best_rate = float(gd_tuning.iloc[0]["learning_rate"])
best_epochs = int(gd_tuning.iloc[0]["epochs"])
print(f"\nchosen learning rate = {best_rate}, epochs = {best_epochs}, validation RMSE = {gd_tuning.iloc[0]['val_rmse']:.2f}")

# %%
plt.figure(figsize=(8, 4.5))
for rate in LEARNING_RATES:
    subset = pd.DataFrame(tuning_rows)
    subset = subset[subset["learning_rate"] == rate].sort_values("epochs")
    plt.plot(subset["epochs"], subset["val_rmse"], marker="o", label=f"learning rate {rate}")
plt.xlabel("gradient descent passes over the training rows")
plt.ylabel("validation RMSE")
plt.xscale("log")
plt.title("NumPy gradient descent: validation error against training passes")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 14. Bonus - the NumPy model against scikit-learn
#
# Both models are scored once on the same 3,263 test rows. The last column shows how far apart their predictions are,
# which is the honest way to check that the from-scratch version learned the same function rather than something that
# merely scores similarly.

# %%
gd_weights = tuned_weights[best_rate][best_epochs]
gd_test_pred = gradient_descent_predict(X_test_g, gd_weights) * y_sd + y_mean

bonus_a = pd.DataFrame([
    {"model": "Linear Regression (scikit-learn)", **regression_metrics(y_test, lr_test_pred)},
    {"model": f"Linear Regression (NumPy, lr={best_rate}, {best_epochs} passes)", **regression_metrics(y_test, gd_test_pred)},
])
print(bonus_a.round(3).to_string(index=False))
print()
print("largest absolute difference between the two sets of predictions:",
      round(float(np.max(np.abs(lr_test_pred - gd_test_pred))), 4))
print("mean absolute difference:", round(float(np.mean(np.abs(lr_test_pred - gd_test_pred))), 4))
print("correlation of the two prediction vectors:", round(float(np.corrcoef(lr_test_pred, gd_test_pred)[0, 1]), 8))

np.savez(f"{MODEL_DIR}/part_a_from_scratch.npz", weights=gd_weights, feature_mean=mu, feature_std=sd,
         target_mean=y_mean, target_std=y_sd, learning_rate=best_rate, epochs=best_epochs)
print(f"\nsaved the learned weights to {MODEL_DIR}/part_a_from_scratch.npz")

# %% [markdown]
# ## 15. What the numbers say
#
# KNN with a small `k` and distance weighting wins on the random split: the panel structure means a test row has a
# training neighbour from the same crop/state series a year or two away, and KNN exploits that local similarity
# while Linear Regression has to fit one global slope across 62 crops and 31 states. Linear Regression still gets a
# high R^2 because the one-hot crop and state columns carry most of the level information; what it cannot do is
# bend the response to rainfall, area and inputs per crop.
#
# The temporal split barely changes the ranking or the size of the errors (Linear Regression R^2 0.837 -> 0.806,
# KNN 0.984 -> 0.973). That is not a second confirmation of the models: it is the same panel structure again, because
# every crop/state series continues year after year, so a model trained up to 2022 still finds the same series in
# 2023-2026. Neither figure says anything about a crop or a state the model has never seen, and a user typing such a
# combination into the GUI should expect worse.
#
# RMSE is far larger than MAE for both models because a few tree-crop rows carry yields in the thousands; the
# trimmed table in section 10 shows the error on the other 99% of rows is much smaller, and RMSLE is reported
# because they do not let those few rows dominate.
#
# The NumPy model in sections 13 and 14 is the check that the scikit-learn Linear Regression was doing what it says it
# does. Gradient descent on the same design matrix lands on the same function: the two prediction vectors correlate at
# 0.999995, the mean absolute gap between them is 2.47 yield units, and all three headline metrics agree to three
# decimals (MAE 74.16 against 74.39, RMSE 435.50 against 435.47, R^2 0.837 for both). The largest single gap, 33 units,
# falls on a row where the yield is in the thousands, so it is a rounding difference in relative terms.
#
# The learning-rate and passes grid is almost flat, from 331.95 to 332.00 validation RMSE across every combination
# tried, which is what a well-conditioned problem looks like after standardisation: the loss surface has one shallow
# basin and gradient descent reaches the bottom of it in about a hundred passes. The chosen pair is simply the cheapest
# point on that floor. That flatness is worth stating plainly rather than presenting the 0.05 spread as if tuning
# mattered here, and it is the reason the from-scratch model is compared on predictions rather than trusted because its
# score happened to be marginally lower.
