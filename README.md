# Machine Learning Project

Three end-to-end machine learning problems on agricultural data - a regression on numerical data, an image
classification and a text classification - plus a Streamlit GUI that loads the trained models and predicts on new
input without retraining.

| Part | Problem | Data | Models |
| --- | --- | --- | --- |
| A | Predict crop yield (regression) | [India Crop Yield Prediction](https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction) | Linear Regression, KNN Regressor |
| B | Cassava leaf disease (5 classes) | [Cassava Leaf Disease Classification](https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification) | Logistic Regression, KNN, K-Means |
| C | Wheat-news relevance (2 classes) | [AMIS Wheat Commodity Media](https://huggingface.co/datasets/faodl/amis-agri-wheat) | Logistic Regression, Linear SVM |

## Results on the test set

| Part | Model | Metric |
| --- | --- | --- |
| A | Linear Regression | MAE 74.39, RMSE 435.47, R2 0.837 |
| A | KNN Regressor (k=5, distance weights) | MAE 12.42, RMSE 137.11, R2 0.984 |
| B | Logistic Regression | accuracy 0.333 |
| B | KNN (k=25, distance weights) | accuracy 0.244 |
| B | K-Means + cluster-to-label mapping | accuracy 0.329, silhouette 0.047 |
| C | Logistic Regression (TF-IDF) | accuracy 0.834 |
| C | Linear SVM (TF-IDF) | accuracy 0.854 |

Bonus work, all compared against the models above on the same test sets:

| Bonus | What it is | Result |
| --- | --- | --- |
| From scratch | Linear Regression by gradient descent, NumPy only | MAE 74.16, RMSE 435.50, R2 0.837; predictions correlate 0.999995 with scikit-learn |
| Ensemble | Hard-voting ensemble of the two Part C models | accuracy 0.836, no gain over its members (McNemar p = 0.68 and 1.00) |
| Arabic | The 122 Arabic chunks of the Part C test set | accuracy 0.853 against 0.830 on the rest of the test set |

Part A's figures are inflated by the panel structure of the dataset and the notebook says so: almost every
validation series also exists in the training data. Part B's accuracy is low because handcrafted HOG and colour
features cannot capture cassava lesion texture; both notebooks discuss this rather than hiding it.

## Repository layout

```
part_a_numerical/part_a_regression.ipynb     Part A notebook, with outputs
part_b_images/part_b_images.ipynb            Part B notebook, with outputs
part_c_text/part_c_text.ipynb                Part C notebook, with outputs
common/mlfeatures.py                         image features and text cleaning shared by notebooks and GUI
gui/app.py                                   Streamlit GUI, three tabs, loads models/ only
models/                                      saved pipelines and their metadata
models/part_a_from_scratch.npz              weights learned by the NumPy gradient descent, with its scaling
scripts/build_notebook.py                    builds a notebook from a .py source with # %% cells
scripts/make_review_bundle.py                dumps a notebook and its outputs as plain text
scripts/prepare_image_subset.py              samples 300 images per class from the Kaggle download
data/                                        Part A and Part C tables (small, committed)
screenshots/                                 plots saved by the notebooks
```

## Install

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Parts A and C are small enough to keep in the repository: `data/crop_yield_*.parquet` and `data/c_*.parquet`.

Part B is 1,500 images (164 MB), so it is not committed. Download the dataset from Kaggle, then build the same
balanced subset the notebook uses:

```
kaggle datasets download -d nirmalsankalana/cassava-leaf-disease-classification
unzip cassava-leaf-disease-classification.zip -d /tmp/cassava
python scripts/prepare_image_subset.py --source /tmp/cassava --per-class 300 --seed 42
```

That writes `data/images/cassava/<class>/` with 300 images per class, which is what the notebook expects.

## Run the notebooks

```
cd part_a_numerical && jupyter notebook part_a_regression.ipynb
cd part_b_images    && jupyter notebook part_b_images.ipynb
cd part_c_text      && jupyter notebook part_c_text.ipynb
```

Each notebook is committed with its outputs, so the numbers can be read without running anything. To re-run, run
all cells top to bottom; the notebooks read `../data` and write `../models` and `../screenshots`, so start Jupyter
from inside the part's folder (or open the notebook from there).

## Launch the GUI

```
streamlit run gui/app.py
```

Three tabs:

* **Part A** - choose a state, crop and season, type the numeric field values, get a predicted yield.
* **Part B** - upload a leaf photo, get the predicted disease class with the probability per class.
* **Part C** - paste a news chunk, get "wheat related" or "not wheat related", plus the cleaned text.

The GUI only loads `models/*.joblib` and the metadata JSON files. It never fits or refits anything.

## Method notes

* Every split is 70/15/15 with a fixed `random_state` (42), stratified in Parts B and C.
* Hyperparameters are chosen on the training rows by 5-fold cross-validation in Part A and on the validation set in
  Parts B and C; the test set is scored once, at the end of each notebook.
* Scalers, the PCA, the one-hot encoder and the TF-IDF vectoriser are fitted on training data only.
* Part A drops `Production` after measuring that `Production / Area` reproduces the target (correlation 0.997), which
  would have been target leakage.
* Part C cleans text for both Latin and Arabic script: HTML and URL removal, lowercasing, digit and punctuation
  removal, Arabic diacritic/tatweel removal and alef/ya/ta-marbuta unification, then English and Arabic stop-words.
* The bonus items are in `report/PROJECT_REPORT.md` under `## Bonus`, with the comparisons the brief asks for. The
  from-scratch model, the voting ensemble and the Arabic slice all reuse the splits and the tuned configurations
  already chosen on the validation set, so none of them was selected on the test set.
