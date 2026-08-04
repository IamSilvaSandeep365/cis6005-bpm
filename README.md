# BPM Prediction System — CIS 6005

Machine learning coursework project predicting song tempo (beats per minute) from audio
features, using the Kaggle Playground Series S5E9 dataset. Includes an end-to-end pipeline
from exploratory data analysis through to a deployed Java web application.

---

## Project Structure

```
cis6005-bpm/
├── notebooks/
│   ├── 01_eda.ipynb          Exploratory data analysis
│   └── 02_models.ipynb       Model training and evaluation
├── java-app/
│   ├── src/
│   │   ├── BpmModel.java     Neural network forward pass (zero dependencies)
│   │   ├── ValidateModel.java Verifies Java output against Keras reference
│   │   └── BpmServer.java    HTTP server, port 8080
│   ├── web/index.html        Browser front end
│   ├── model.txt             Exported weights, biases and scaler parameters
│   └── reference_test.txt    Known input/output pair for validation
├── models/                   Serialised models and Kaggle submissions
├── eda_charts/               Generated figures
└── data/                     Not tracked — see Setup below
```

---

## Setup

### 1. Get the data

The `data/` folder is excluded from version control due to file size. Download the dataset
from Kaggle (Playground Series, Season 5 Episode 9) and place the files as follows:

```
data/train.csv
data/test.csv
data/sample_submission.csv
```

### 2. Create the Python environment

```bash
conda create -n bpm python=3.11
conda activate bpm
pip install pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn jupyterlab
```

### 3. Run the notebooks

```bash
jupyter lab
```

Run `01_eda.ipynb` first, then `02_models.ipynb`. The second notebook writes the trained
models to `models/` and exports `java-app/model.txt`.

---

## Running the Web Application

Requires JDK 17 or later. From the `java-app` directory:

```bash
javac -d out src/*.java
java -cp out BpmServer
```

Then open <http://localhost:8080> in a browser.

To verify the Java port reproduces the Keras model:

```bash
java -cp out ValidateModel
```

This compares against `reference_test.txt` and should agree to within approximately
1.5 × 10⁻⁶.

---

## Results

All models were evaluated on a held-out validation split. RMSE is in beats per minute.

| Model | RMSE | R² | Training time (s) |
|---|---|---|---|
| XGBoost | 26.4403 | 0.000365 | 5.4 |
| ANN (Keras) | 26.4409 | 0.000322 | 304.3 |
| Random Forest | 26.4416 | 0.000269 | 187.1 |
| Linear Regression | 26.4439 | 0.000095 | 0.3 |
| Baseline (mean) | 26.4454 | −0.000017 | — |

### Interpretation

The headline finding is that **no model meaningfully outperforms the mean baseline**. The
best model, XGBoost, improves RMSE by roughly 0.005 BPM and explains under 0.04% of
variance in the target.

This is a property of the dataset rather than a failure of method. Exploratory analysis
found near-zero correlations between every audio feature and the target, so the models are
behaving correctly by converging on predictions close to the global mean. The neural
network's collapse toward a near-constant output of approximately 117–119 BPM is the same
result expressed through a different architecture.

---

## Neural Network Architecture

```
Input (9 features, standardised)
  → Dense 64, ReLU  → Dropout
  → Dense 32, ReLU  → Dropout
  → Dense 16, ReLU
  → Dense 1, linear
```

Trained weights are exported to `java-app/model.txt` in plain text, alongside the scaler's
mean and standard deviation, allowing `BpmModel.java` to reproduce inference with no
external libraries.

---

## Methodological Notes

- **Scaler fitting.** `fit_transform` is applied only to the training split; validation and
  test data use `transform` with the training-set parameters. This avoids leaking
  distributional information across the split.
- **Reproducibility.** Random seeds are fixed for NumPy, TensorFlow and all scikit-learn
  estimators so reported figures can be reproduced exactly.
- **Regularisation.** Dropout was retained in the ANN despite the absence of overfitting,
  as a deliberate architectural choice documented in the report.
- **Multiple comparisons.** Correlation tests across all features were corrected for
  multiple comparisons before drawing conclusions about significance.
- **Axis scaling.** Charts using zoomed vertical axes are labelled as such, since the
  differences between models are small enough that unzoomed axes would render them
  invisible.

---

## Academic Context

Submitted for CIS 6005, BSc Data Science, Cardiff Metropolitan University.
