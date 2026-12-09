# Handwritten Digit Recognition --- Set C

A reproducible 10-class handwritten-digit classification solution using
the Scikit-learn Digits dataset. The implementation uses two Python
files: `train.py` for exploration, preprocessing, model comparison and
evaluation; and `predict.py` for command-line inference and the optional
FastAPI endpoint.

## Requirements and dataset

-   Python 3.10 or newer
-   CPU; no GPU required
-   Dependencies listed in `requirements.txt`
-   Dataset: `sklearn.datasets.load_digits()` (1,797 samples, 8×8
    grayscale images, 64 flattened features, labels 0--9)
-   Original pixel values are integers in the range 0--16. No manual
    dataset download is needed.

Install dependencies from this directory:

``` bash
python -m pip install -r requirements.txt
```

## Train, validate and evaluate

``` bash
python train.py
```

The script uses an 80/20 stratified train/test split with
`random_state=42`. All scaling is fitted inside each model pipeline, so
cross-validation folds do not share fitted preprocessing. Model
selection uses only 5-fold
`StratifiedKFold(shuffle=True, random_state=42)` on the training
partition. The held-out test partition is used for final evaluation
only.

The three required models are Dummy Classifier, KNN (5 neighbors) and
Logistic Regression. KNN and Logistic Regression use `StandardScaler`
inside their pipelines. The selected complete pipeline is saved as
`model.joblib`.

### Recorded results

The following values are from the included `model_metrics.csv` and
`outputs/training_summary.json`. Runtime depends on the computer and
current system load; the recorded times are illustrative measurements
from the included run.

  -----------------------------------------------------------------------------
  Model           5-fold CV  CV macro F1   CV elapsed    Final fit     Held-out
                   accuracy                       (s,          (s,         test
                                            recorded)    recorded)     accuracy
  ------------ ------------ ------------ ------------ ------------ ------------
  KNN                97.56%       97.56%        5.459        0.030       96.39%

  Logistic           96.80%       96.79%        4.538        0.108       97.22%
  Regression                                                       

  Dummy              10.09%        1.83%        9.838        0.013       10.00%
  Classifier                                                       
  -----------------------------------------------------------------------------

KNN is selected because it has the highest mean cross-validation
accuracy (97.56%). Logistic Regression has a higher score on this
particular held-out test split, but the test set must not be used to
choose a model; therefore the CV-based selection is retained.

### Final held-out metrics for selected KNN

-   Accuracy: **96.39%**
-   Macro precision: **96.46%**
-   Macro recall: **96.37%**
-   Macro F1: **96.34%**
-   Misclassified test images: **13 of 360**

## Error analysis

The most frequent off-diagonal confusion in the included confusion
matrix is actual digit **8 predicted as 1** (3 cases), followed by
actual **4 predicted as 7** (2 cases). There is also one case each of
9→6, 9→8 and 8→2 among the next most frequent pairs. These are plausible
visual ambiguities in small 8×8 images: downsampling removes stroke
detail, and individual handwriting styles can make loops, joins or
stroke endings resemble another class. These are observations from this
test split, not universal properties of the digits dataset.

## Generated files

Running `train.py` creates or refreshes:

-   `model.joblib` --- selected fitted preprocessing/model pipeline
-   `model_metrics.csv` --- CV, runtime and test comparison for all
    models
-   `figures/sample_digits.png` --- 10 sample digits
-   `figures/class_distribution.png` --- class frequencies
-   `figures/pixel_distribution.png` --- pixel intensity distribution
-   `figures/mean_digit_images.png` --- mean image per class
-   `figures/confusion_matrix.png` --- labeled 10×10 confusion matrix
-   `figures/misclassified_digits.png` --- incorrectly classified test
    examples
-   `outputs/classification_report.json` --- per-class evaluation report
-   `outputs/training_summary.json` --- split, metrics and top
    confusions
-   `outputs/test_set_predictions.csv` --- held-out predictions
-   `example_input.json` --- a valid 8×8 example input

## Make a prediction from the terminal

After training:

``` bash
python predict.py example_input.json
```

The input JSON must contain a `pixels` key with exactly eight rows of
eight finite numeric values, each between 0 and 16. The script returns
the predicted digit and probabilities for all ten classes.

## Automated tests

After training has created `model.joblib`, run:

``` bash
python -m unittest discover -s tests -v
```

The tests cover the home endpoint, valid prediction, probability output,
invalid dimensions, out-of-range values and non-finite values.

## Optional FastAPI bonus

After training, start the API:

``` bash
python -m uvicorn predict:app --reload
```

Open `http://127.0.0.1:8000/docs` locally and try `POST /predict` with
an object containing an 8×8 `pixels` matrix. The endpoint returns the
predicted digit and class probabilities. Stop the server with `Ctrl+C`.

## Limitations and special reasoning question

This model accepts only 8×8 grayscale pixel matrices in the Digits
dataset's 0--16 intensity convention. A random phone-camera photo is not
directly compatible: it is usually a larger RGB image with background,
lighting variation, perspective, margins and potentially multiple
objects. A separate image-processing step would be needed to locate and
crop one digit, remove/normalize the background, convert to grayscale,
resize/resample to 8×8, align/center it and map intensities to the
training convention. Even then, camera-image handwriting may differ from
the dataset's distribution, so performance is not guaranteed without
representative training data.

## Model interpretation and reproducibility

-   **Dummy Classifier:** majority-class reference baseline; very
    interpretable, but does not learn digit shapes.
-   **KNN:** predicts from nearby training examples; intuitive and
    non-parametric, but inference can be slower as the training set
    grows and decisions are less compact to explain globally.
-   **Logistic Regression:** learns class-specific linear coefficients;
    relatively interpretable through coefficients and efficient at
    prediction, but linear decision boundaries may not capture all shape
    variation.

All reported test metrics are from the fixed held-out split.
Cross-validation is performed only on the training split. Re-running may
produce different runtime measurements because they depend on the
machine, but fixed data splitting and model settings make the experiment
reproducible.

## AI assistance disclosure

Disclose any substantive AI assistance used to create or revise this
submission, as required by the assessment instructions. Be prepared to
explain the preprocessing pipeline, cross-validation, model selection,
metrics, common errors and prediction input format.

## Testing and verification

Run the automated test suite:

``` bash
python -m unittest discover -s tests -v
```

The test suite should verify: - API home/health endpoint - Valid
prediction request - Prediction probability output - Invalid matrix
dimensions - Pixel values outside the 0--16 range - Non-finite pixel
values such as NaN or infinity

Only report tests as passed after running this command successfully on
the submitted project.
