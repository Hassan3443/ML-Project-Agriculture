# Machine Learning Project - Report

Three supervised problems on agricultural data plus a GUI. All numbers below are copied from the executed
notebooks (`part_a_numerical/`, `part_b_images/`, `part_c_text/`), which are committed with their outputs. Every split
uses `random_state=42`; every scaler, encoder, PCA and TF-IDF vectoriser is fitted on training rows only; the test set
is scored once per notebook.

---

## Part A - Crop yield regression

### A1. Dataset

*India Crop Yield Prediction (2000-2026)*, https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction.
Two released parquet files (17,400 and 4,350 rows) are pooled back into the 21,750-row raw table and re-split by us.

| Item | Value |
| --- | --- |
| Rows | 21,750 |
| Target | `Yield`, continuous, median 1.1, max 21,105, skewness 11.8 |
| Categorical features | State (31 values), Crop (62), Season (6) |
| Numeric features | Year, Area, Annual_Rainfall, Fertilizer, Pesticide |
| Missing values | none in the released table |
| Train / validation / test | 15,225 / 3,262 / 3,263 (70 / 15 / 15) |

### A2. Preprocessing and features

`Production` was removed. Yield is production per unit area, and `corr(Production / Area, Yield) = 0.997`, so keeping
the column would have let the model read the answer off the target's own definition. That check is the first thing the
notebook does after the EDA.

The remaining columns are one-hot encoded (categorical) and standardised (numeric) inside a single
`ColumnTransformer`, giving **104 features**. The transformer is fitted on the training rows and reused unchanged for
validation, test, the temporal split and the GUI.

### A3. Models and hyperparameters

| Model | Hyperparameters tried | Chosen on | Final |
| --- | --- | --- | --- |
| Linear Regression | none | - | - |
| KNN Regressor | k in {1,2,3,5,7,9,11,15,21,31,51,75} x {uniform, distance} | 5-fold CV on the training rows, confirmed on validation | k=5, distance |
| Target transform | raw vs log(1+y), for both models | 5-fold CV on the training rows | raw (CV RMSE 272 vs 337 for KNN, 384 vs 508 for LR) |

### A4. Results on the test set

| Model | MAE | RMSE | R2 | RMSLE |
| --- | --- | --- | --- | --- |
| Linear Regression | 74.39 | 435.47 | 0.837 | 1.851 |
| KNN Regressor (k=5, distance) | 12.42 | 137.11 | 0.984 | 0.380 |

![Predicted vs actual](../screenshots/part_a_predicted_vs_actual.png)

Robustness checks in the notebook: the same models refitted on rows up to 2022 and scored on 2023-2026 give
LR R2 0.806 / MAE 70.92 and KNN R2 0.973 / MAE 17.06; Linear Regression produces 1,468 negative predictions on the test
set, which a non-negative target cannot have; and the top 1% of yields (above 5,964) carries most of the RMSE.

### A5. Comparison and discussion

KNN wins clearly, and the reason is the shape of the data rather than a better algorithm. The table is a panel: the
same (State, Crop, Season) combination reappears every year, so a test row almost always has a training neighbour from
the same series one or two years away. The notebook measures this instead of assuming it: 1,023 of the 1,047
validation series also appear in the training data, and the median distance to the nearest training row is 0.26 in
standardised space. KNN exploits that local similarity; Linear Regression has to fit one global slope across 62 crops
and 31 states, which is why it does well on the crop level effects encoded in the one-hot columns but badly on the
extreme rows.

That also means the headline R2 overstates what the model can do for a crop or state it has never seen, and the
temporal split shows the same thing: the numbers barely move, because a temporal split still keeps every series in the
training data. For a user typing an arbitrary combination into the GUI, the honest expectation is worse than 0.98.

The from-scratch NumPy model in the Bonus section reproduces the scikit-learn Linear Regression almost exactly, which is
the check that the fitted model is doing what its name says.

---

## Part B - Cassava leaf disease classification

### B1. Dataset

*Cassava Leaf Disease Classification*, https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification.
The full release has about 21,000 images; this project uses a balanced subset of 1,500 (300 per class, sampled with
`scripts/prepare_image_subset.py`, `--seed 42`), because the full set is 3.5 GB and the pipeline is CPU-only.

| Class | Images | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| Bacterial Blight | 300 | 210 | 45 | 45 |
| Brown Streak Disease | 300 | 210 | 45 | 45 |
| Green Mottle | 300 | 210 | 45 | 45 |
| Healthy | 300 | 210 | 45 | 45 |
| Mosaic Disease | 300 | 210 | 45 | 45 |

Original image size is 800x600 for every file; after resizing, 128x128. Splits are 1,050 / 225 / 225 (70 / 15 / 15),
stratified.

### B2. Preprocessing and features

Bilinear resize to 128x128, which squeezes the 4:3 frame into a square, then pixel normalisation to [0, 1]. Flattened
pixels would be 49,152 values; instead each image becomes **1,812 features**: 1,764 from HOG on the grayscale image
(9 orientations, 16x16 cells, 2x2 blocks, L2-Hys normalisation) and 48 from an HSV colour histogram (16 bins per
channel). A `StandardScaler` and a PCA fitted on the training features reduce this to 100 components, which keep 66.2%
of the variance.

### B3. Models and hyperparameters

| Model | Hyperparameters tried | Chosen on | Final |
| --- | --- | --- | --- |
| Logistic Regression | C in {0.001, 0.003, 0.01, 0.03, 0.1, 1.0} | validation accuracy | C=0.003 |
| KNN Classifier | k in {1,3,5,7,11,15,25,35} x {uniform, distance} | validation accuracy | k=25, distance |
| K-Means | n_clusters=5 (one per class) | fixed | k=5, n_init=10 |

### B4. Results on the test set

| Model | Type | Test accuracy |
| --- | --- | --- |
| Majority-class baseline | baseline | 0.200 |
| Logistic Regression | supervised | 0.333 |
| K-Means + majority naming | unsupervised + naming | 0.329 |
| KNN (k=25, distance) | supervised | 0.244 |

![Confusion matrices](../screenshots/part_b_confusion_matrices.png)

Logistic Regression, per class (test, 45 images each): Bacterial Blight P 0.517 / R 0.333 / F1 0.405; Brown Streak
0.366 / 0.333 / 0.349; Green Mottle 0.283 / 0.289 / 0.286; Healthy 0.349 / 0.333 / 0.341; Mosaic 0.258 / 0.378 / 0.306.
Macro averages: precision 0.354, recall 0.333, F1 0.337.

K-Means, cluster to label mapping (from the training images): cluster 0 -> Bacterial Blight (213 images, 39.0% pure),
cluster 1 -> Brown Streak (135, 25.2%), cluster 2 -> Brown Streak (122, 26.2%), cluster 3 -> Mosaic (409, 29.6%),
cluster 4 -> Brown Streak (171, 32.7%). Silhouette on the fit data 0.042; ARI on the test set 0.046; NMI 0.097.

![K-Means confusion matrix](../screenshots/part_b_kmeans_confusion.png)

### B5. Comparison and discussion

All three models sit 4 to 13 points above a 0.20 baseline, and the top two are within one standard error of each other
on 225 test images, so no model separates the classes. The ablations show why: colour histograms alone reach 0.338 on
validation, HOG alone 0.29, both together 0.31, and training accuracy is 1.0 for both classifiers. The features
memorise the training images and do not transfer, and a 128x128 thumbnail of an 800x600 field photo has already lost
most of the lesion texture these five classes are defined by. A convolutional network is the right tool here; the value
of this part is the pipeline, the ablations and an honest number.

Where the errors go: KNN collapses onto Mosaic Disease for 122 of 225 test images. Logistic Regression spreads its
errors over every pair, with Mosaic recalled best (17 of 45) and Green Mottle worst (13 of 45, of which 18 go to Mosaic
and 6 each to Brown Streak and Healthy). K-Means ends with three of its five clusters named Brown Streak, so Green
Mottle and Healthy can never be predicted and their F1 is 0. K-Means is unsupervised grouping followed by a supervised
naming step, and the naming is many-to-one; that is the structural reason its accuracy cannot exceed the supervised
models even when its clusters are sensible.

---

## Part C - Wheat-news relevance classification

### C1. Dataset

*AMIS Wheat Commodity Media Dataset*, https://huggingface.co/datasets/faodl/amis-agri-wheat. Multilingual news chunks
labelled for whether their main content concerns the wheat commodity.

| Item | Value |
| --- | --- |
| Texts | 5,143 chunks |
| Articles | 2,643 distinct article URLs |
| Classes | 3,119 not wheat related (60.6%), 2,024 wheat related (39.4%) |
| Languages | Latin script 3,383, Arabic 899, Cyrillic 861 |
| Label rate by script | Latin 45.6%, Arabic 33.4%, Cyrillic 21.0% |
| Train / validation / test | 3,644 / 742 / 757 chunks, split by article, no article on two sides |

The split is grouped by article, not by chunk. Chunks are consecutive pieces of the same story and share wording, so a
random split would have scored the model on text it had already read. Grouping costs a little class balance (39.9% /
37.9% / 38.0% positive) and is the honest choice.

### C2. Preprocessing and features

Every chunk is stripped of HTML tags and URLs, lowercased, Arabic-normalised (diacritics and tatweel removed, alef, ya
and ta-marbuta unified), stripped of digits and punctuation, and filtered through 556 stop-words covering English,
Arabic, Spanish, French, Portuguese and Russian, normalised the same way as the text. Mean length after cleaning is 64
tokens.

Features are TF-IDF. Two vectorisers were compared at their own best regularisation: word 1-2 grams (22,372 terms) and
character 3-5 grams within word boundaries (108,602 terms). The character model won by 9 texts out of 742, which is a
tie; it was kept because it handles the Arabic and Russian morphology better in principle, and the report treats the
margin as noise rather than as a finding.

### C3. Models and hyperparameters

| Model | Hyperparameters tried | Chosen on | Final |
| --- | --- | --- | --- |
| TF-IDF + Logistic Regression | C in {0.1, 0.3, 1.0, 3.0, 10.0, 30.0} per vectoriser | validation accuracy | char_wb 3-5, C=10 |
| TF-IDF + Linear SVM | C in {0.01, 0.03, 0.1, 0.3, 1.0, 3.0} | validation accuracy | C=1.0 |

### C4. Results on the test set

| Model | Accuracy | Positive-class F1 |
| --- | --- | --- |
| Majority-class baseline | 0.620 | - |
| Logistic Regression | 0.834 | 0.783 |
| Linear SVM | 0.835 | 0.786 |

![Confusion matrices](../screenshots/part_c_confusion_matrices.png)

Logistic Regression: 404 / 469 negative chunks correct (precision 0.869, recall 0.861, F1 0.865) and 227 / 288 positive
chunks correct (precision 0.777, recall 0.788, F1 0.783). Linear SVM is within one text of that. The 95% interval on
accuracy is +/- 2.7 points, and McNemar on the paired errors gives 8 versus 7 disagreements, chi2 = 0.0, p = 1.0.

Accuracy by script: Latin 0.822 (LR) / 0.826 (SVM), Arabic 0.852 / 0.836, Cyrillic 0.862 / 0.869.

### C5. Comparison and discussion

The two models are indistinguishable, which is what a linear model on a 108k-feature sparse matrix does when the
classes are largely separated by vocabulary: the strongest fragments pushing towards "wheat related" are `trig`,
`trigo`, `blé`, and the strongest pushing away are `soj`, `soy`, `corn`. Linear SVM has the edge in principle because it
maximises the margin, and here it wins by exactly one test text, so the honest conclusion is that regularised linear
models are the right family for this data and the choice between them does not matter.

Both models are better at rejecting unrelated news than at catching wheat news (recall 0.86 against 0.79), which follows
from the 61/39 imbalance: the negative class is larger, so the decision boundary drifts towards it. Positive-class F1,
0.783, is the number to quote for this task rather than accuracy.

The ceiling is the labels, not the model. Chunks are labelled individually inside an article, so a story about Russian
wheat export prices can have chunks labelled 1, 1 and 0 depending on what each paragraph says; several of the
misclassified chunks are plainly about wheat. Training accuracy is 0.996, so the models have memorised the training
matrix while held-out accuracy stays at 0.83 - high variance, held in check by regularisation.

The voting ensemble and the Arabic slice in the Bonus section add two more comparisons: the vote does not beat its
members, and the Arabic chunks score slightly above the rest of the test set.

---

## Bonus

Three bonus items are attempted: a model written from scratch in NumPy, a voting ensemble, and an Arabic evaluation.
The first two are complete and compared against their baselines on the same test set. The third is a slice of the
existing corpus rather than a separate Arabic dataset, so it is claimed only in part.

### Bonus 1 - Linear Regression from scratch in NumPy (Part A)

Gradient descent on the mean squared error, written with nothing but array arithmetic: no `sklearn.linear_model`, no
solver. The design matrix is the same one the scikit-learn models saw, standardised column by column with training
statistics, and the target is standardised inside the loop only to keep the step size workable, then mapped back to
yield units before any metric is computed. The learning rate and the number of passes were chosen on the validation
set (learning rate 0.1, 100 passes, validation RMSE 331.95); the test set was scored once.

| Model | MAE | RMSE | R2 | RMSLE |
| --- | --- | --- | --- | --- |
| Linear Regression (scikit-learn) | 74.394 | 435.474 | 0.837 | 1.850 |
| Linear Regression (NumPy, gradient descent) | 74.158 | 435.500 | 0.837 | 1.871 |

The two models are the same function. Their prediction vectors correlate at 0.999995, the mean absolute gap between
them is 2.47 yield units, and all three required metrics agree to three decimals. The largest single gap, 33.3, falls
on a row whose yield is in the thousands, so it is a rounding difference in relative terms rather than a different fit.

The honest caveat is that the tuning grid is almost flat: every learning-rate and pass-count combination lands between
331.95 and 332.00 validation RMSE. That is what a well-conditioned problem looks like after standardisation, and it
means the chosen pair is the cheapest point on a floor rather than a meaningfully better setting. The from-scratch
model is therefore justified by the agreement of its predictions with the fitted one, not by its score being marginally
lower. The learned weights are saved to `models/part_a_from_scratch.npz` with the standardisation parameters, so the
claim can be checked without re-running the notebook.

### Bonus 2 - Voting ensemble in Part C

A hard-voting ensemble over the two models already built, using their chosen configurations. Hard voting is used because
`LinearSVC` has no `predict_proba`, and inventing probabilities for it would make the combination something other than
the plain majority vote the brief describes.

| Model | Validation accuracy | Test accuracy | Macro F1 | Positive-class F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.8450 | 0.8336 | 0.8239 | 0.7828 |
| Linear SVM | 0.8356 | 0.8349 | 0.8257 | 0.7856 |
| Voting ensemble | 0.8410 | 0.8362 | 0.8260 | 0.7840 |

The ensemble did not improve on its members, and the evidence is consistent at both stages. On validation it is already
behind its best member (0.8410 against 0.8450), so it was carried forward for the comparison rather than adopted as the
final model. On the test set it edges ahead by one text out of 757, and McNemar on the paired errors gives p = 0.68
against Logistic Regression (2 disagreements in its favour, 4 against) and p = 1.00 against the SVM (4 and 5). The
ensemble and Logistic Regression disagree on 6 of the 757 test chunks in total.

That is the expected outcome for hard voting between two linear models fitted on the same 108,602 features: both members
make nearly the same mistakes, so a majority vote has almost nothing to correct. Voting bought no accuracy here, and the
reason is a lack of diversity between the members rather than a fault in the combination.

![Ensemble confusion matrices](../screenshots/part_c_ensemble_confusion_matrices.png)

### Bonus 3 - The Arabic slice of Part C

The corpus is multilingual and the cleaning already normalises Arabic, so the Arabic chunks can be scored separately to
show the model is not only working on Latin text. Of the 757 test chunks, 122 are Arabic.

| Model | Arabic chunks (122) | Non-Arabic chunks (635) |
| --- | --- | --- |
| Logistic Regression | 0.8525 | 0.8299 |
| Linear SVM | 0.8361 | 0.8346 |
| Voting ensemble | 0.8443 | 0.8346 |

Arabic accuracy is not lower than the rest of the test set, so the Arabic preprocessing is not costing accuracy. This is
a slice of the multilingual test set, not a separate Arabic dataset, so it is claimed as partial credit for the Arabic
bonus item and should be read as evidence that the cleaning handles Arabic well rather than as a standalone Arabic
model.

---

## GUI

Streamlit, three tabs, one per part. It loads the saved pipelines from `models/` and never fits anything. Part A takes
a state, crop, season and the numeric field values and returns a predicted yield; Part B takes an uploaded image,
extracts the same 1,812 features and returns the class with a probability chart; Part C takes typed text, applies the
same cleaning function and stop-word list as training, and returns the class with its probability.

![Part A tab](../screenshots/gui_part_a.png)

![Part B tab](../screenshots/gui_part_b.png)

![Part C tab](../screenshots/gui_part_c.png)

---

## Reproducing the numbers

```
pip install -r requirements.txt
python scripts/prepare_image_subset.py --source <kaggle download> --per-class 300 --seed 42
cd part_a_numerical && jupyter nbconvert --to notebook --execute --inplace part_a_regression.ipynb
cd ../part_b_images && jupyter nbconvert --to notebook --execute --inplace part_b_images.ipynb
cd ../part_c_text && jupyter nbconvert --to notebook --execute --inplace part_c_text.ipynb
streamlit run gui/app.py
```

Each notebook rebuilds the models it saves, so the GUI always matches the numbers in this report.

## Contribution

Hassan Ashraf built all three parts, the GUI and this report. The team repository for the course submission is separate
from this one; this repository is the individual build of the full project.
