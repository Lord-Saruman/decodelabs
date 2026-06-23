# PRD: Data Classification Using AI
**DecodeLabs Industrial Training — AI Track | Project 2**
**Batch:** 2026 | **Status:** Active | **Priority:** P0 (Vital bridge to professional development)

---

## 1. Overview

### 1.1 Summary

Build a complete supervised machine learning pipeline that trains a K-Nearest Neighbors classifier on the Iris dataset, evaluates it using professional-grade metrics, and demonstrates command of the full data science workflow: load → scale → split → train → predict → validate.

This is the pivot point from Project 1's deterministic world into probabilistic, learned intelligence. The machine no longer follows rules you wrote — it derives rules from history you provide.

### 1.2 The Paradigm Shift

The brief frames this as a fundamental change in how intelligence is constructed:

| Axis | Project 1 (Heuristic) | Project 2 (Supervised Learning) |
|------|-----------------------|----------------------------------|
| Logic source | You write it | Machine derives it |
| Decision boundary | Explicit IF/THEN graph | Learned from labeled examples |
| Scalability | Breaks at complexity | Generalizes to unseen data |
| Failure mode | Spaghetti rule-graph | Overfitting / underfitting |
| Transparency | Full white-box | Partially interpretable (KNN is glass-box) |

The brief's core statement: *"We do not write the rules. We provide history, and the machine derives the logic."*

### 1.3 Why KNN as the First Algorithm

KNN (K-Nearest Neighbors) is the ideal entry point into ML because:
- It has no training phase — it literally memorizes the training data. This makes the "learning" process completely transparent.
- Its decision logic is human-readable: "You are classified as whatever your nearest K neighbors are."
- It fails in predictable, understandable ways — which teaches the over/underfitting intuition.
- It is distance-based, which makes feature scaling a hard requirement — not optional good practice.

---

## 2. Problem Statement

Given a flower's four measurements (sepal length, sepal width, petal length, petal width), correctly identify its species (Setosa, Versicolor, or Virginica) — using a model trained on historical labeled examples, not hand-coded rules.

The secondary problem the brief surfaces: **accuracy alone is a lie**. A model that achieves 90% accuracy on an imbalanced dataset may be completely blind to a minority class. You need to go deeper — Confusion Matrix and F1 Score are the real diagnostic instruments.

---

## 3. Goals

### 3.1 Primary Goals

- Build a functional KNN classification pipeline on the Iris dataset using scikit-learn.
- Apply `StandardScaler` before training — this is not optional for KNN.
- Perform a proper 80/20 train-test split with shuffling.
- Evaluate using both accuracy AND a confusion matrix AND F1 score.
- Demonstrate understanding of the K hyperparameter and its trade-offs.

### 3.2 Non-Goals

- No neural networks, no deep learning — those are Project 3+.
- No custom implementation of KNN from scratch (use scikit-learn).
- No cross-validation or hyperparameter search grid (stretch goal only).
- No web interface — script or Jupyter notebook output is sufficient.

---

## 4. Dataset Specification

### 4.1 The Iris Benchmark

This is one of the most studied datasets in ML history. It was introduced by statistician Ronald Fisher in 1936 and remains the canonical first classification problem.

| Property | Value |
|----------|-------|
| Total samples | 150 |
| Class balance | Balanced (50 per class) |
| Number of classes | 3 |
| Number of features | 4 |
| Missing values | None |
| Source | `sklearn.datasets.load_iris()` |

### 4.2 Feature Schema

| Feature | Variable Name | Unit | Range |
|---------|--------------|------|-------|
| Sepal Length | `sepal length (cm)` | cm | 4.3 – 7.9 |
| Sepal Width | `sepal width (cm)` | cm | 2.0 – 4.4 |
| Petal Length | `petal length (cm)` | cm | 1.0 – 6.9 |
| Petal Width | `petal width (cm)` | cm | 0.1 – 2.5 |

### 4.3 Target Classes

| Label | Integer | Species |
|-------|---------|---------|
| 0 | 0 | Iris Setosa (most distinct, easiest to classify) |
| 1 | 1 | Iris Versicolor (overlaps with Virginica) |
| 2 | 2 | Iris Virginica (most easily confused with Versicolor) |

The feature ranges are all in centimeters but vary significantly in magnitude — petal length spans nearly 6 cm, sepal width only 2.4 cm. Without scaling, KNN's distance metric will be dominated by the largest-range features.

---

## 5. Architecture

### 5.1 The Full Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│                     PROJECT 2 PIPELINE                            │
│                                                                    │
│  ┌─────────────┐   ┌───────────────┐   ┌────────────────────────┐│
│  │    INPUT    │──▶│    PROCESS    │──▶│        OUTPUT          ││
│  │             │   │               │   │                        ││
│  │ Iris Domain │   │ 80/20 Split   │   │ Confusion Matrix       ││
│  │     +       │   │      +        │   │         +              ││
│  │ Std Scaling │   │ KNN Algorithm │   │ F1 Score               ││
│  └─────────────┘   └───────────────┘   └────────────────────────┘│
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 Phase Breakdown

**Phase 1 — Input: Data Loading & Scaling**

Raw Iris data is loaded via scikit-learn. Features are then passed through `StandardScaler` which transforms each feature to have mean = 0 and variance = 1. This levels the playing field for KNN's Euclidean distance calculation.

```
Raw features: sepal_length ∈ [4.3, 7.9], petal_width ∈ [0.1, 2.5]
→ StandardScaler →
Scaled features: all features ∈ [-2, +2] approximately
```

Without this, a 1-unit change in sepal length would carry more weight than a 1-unit change in petal width, purely due to raw magnitude — not biological significance.

**Phase 2 — Process: Split + Train**

Data is shuffled randomly then split 80/20. The 20% test set is locked — it is never seen by the model during training. KNN "training" is technically just memorizing the training set; there are no weight updates or gradient steps. The algorithm stores all training points and at prediction time, computes distances to find the K nearest training examples.

**Phase 3 — Output: Predict + Evaluate**

The model classifies each test sample. Evaluation goes beyond raw accuracy to examine the confusion matrix (which reveals exactly which classes are being confused with which) and F1 score (which balances precision and recall).

---

## 6. Technical Concepts You Must Understand

### 6.1 The Gatekeeper Rule: Why Scaling Is Mandatory

KNN classifies by Euclidean distance:

```
d = √((x₁-x₁')² + (x₂-x₂')² + (x₃-x₃')² + (x₄-x₄')²)
```

If one feature has values in range [0, 1000] and another in [0, 1], the large-range feature will dominate the distance calculation completely — effectively making the other features irrelevant. `StandardScaler` removes this bias by normalizing all features to the same scale.

**Critical rule:** Fit the scaler ONLY on training data, then transform both train and test:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
X_test_scaled  = scaler.transform(X_test)         # transform ONLY — never fit on test
```

Fitting the scaler on test data would be **data leakage** — you'd be using test set statistics to inform your training process, invalidating your evaluation.

### 6.2 The Algorithm: K-Nearest Neighbors

The Proximity Principle: *"Similar things exist in close proximity."*

For a new data point `p`:
1. Compute the distance from `p` to every training point.
2. Sort by distance, take the K closest.
3. Majority vote among the K neighbors determines the class.

At K=5, if 3 neighbors are Setosa and 2 are Versicolor, the prediction is Setosa.

### 6.3 Tuning the Engine: Choosing K

The K hyperparameter controls the bias-variance trade-off:

| K Value | Behavior | Risk |
|---------|----------|------|
| K=1 | Memorizes every training point, draws jagged boundaries | Overfitting — noise sensitivity |
| K=optimal | Smooth decision boundary | Generalizes well to unseen data |
| K=100+ | Boundary becomes a straight line, almost ignores local structure | Underfitting — generic predictions |

**The Elbow Method:** Plot error rate vs K value. The optimal K is at the "elbow" of the curve — where decreasing K further gives diminishing returns but increasing K causes significant performance degradation.

For the Iris dataset, K=5 is the canonical starting point. You should verify by running K from 1 to 20 and plotting error rates.

### 6.4 The Shuffle Requirement

The Iris dataset is sorted by class (first 50 rows = Setosa, next 50 = Versicolor, last 50 = Virginica). If you split without shuffling, your test set will contain only Virginica samples, making training and evaluation completely invalid.

`train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)`

`random_state=42` ensures reproducibility — the same shuffle every run.

### 6.5 The Accuracy Mirage

The brief is emphatic on this: **90% accuracy is a lie** on imbalanced datasets. On Iris (balanced), accuracy is a reasonable metric. But understanding why it fails is the lesson.

Consider a dataset with 95% class A and 5% class B. A model that predicts class A for everything achieves 95% accuracy — while being completely useless. This is why you need:

**Precision** = TP / (TP + FP) — "Of everything I said was class X, how many actually were?"

**Recall** = TP / (TP + FN) — "Of all actual class X samples, how many did I catch?"

**F1 Score** = 2 × (Precision × Recall) / (Precision + Recall) — harmonic mean, penalizes extreme imbalance between the two.

**The Confusion Matrix** gives you the full diagnostic picture:

```
                  PREDICTED
                  Setosa | Versicolor | Virginica
ACTUAL  Setosa  [  TP   |     FP     |    FP    ]
     Versicolor [  FN   |     TP     |    FP    ]
      Virginica [  FN   |     FN     |    TP    ]
```

The diagonal is correct predictions. Off-diagonal entries reveal which classes are being confused — in Iris, Versicolor and Virginica have overlapping feature distributions, so expect some confusion there.

---

## 7. Functional Requirements

### 7.1 Core Requirements (mandatory for badge)

| ID | Requirement | Detail |
|----|-------------|--------|
| FR-01 | Load the Iris dataset | Use `sklearn.datasets.load_iris()` |
| FR-02 | Explore the data | Print shape, feature names, class names, first 5 rows |
| FR-03 | Apply StandardScaler | Fit on train, transform both train and test |
| FR-04 | Perform 80/20 train-test split | With shuffling and fixed random_state |
| FR-05 | Instantiate KNN with K=5 | `KNeighborsClassifier(n_neighbors=5)` |
| FR-06 | Train the model | `model.fit(X_train_scaled, y_train)` |
| FR-07 | Generate predictions | `model.predict(X_test_scaled)` |
| FR-08 | Print accuracy score | `accuracy_score(y_test, predictions)` |
| FR-09 | Print confusion matrix | `confusion_matrix(y_test, predictions)` |
| FR-10 | Print F1 score | `f1_score(y_test, predictions, average='weighted')` |

### 7.2 Extended Requirements (portfolio quality)

| ID | Requirement | Detail |
|----|-------------|--------|
| FR-11 | K value experiment | Test K from 1-20, identify elbow, justify chosen K |
| FR-12 | Classification report | Full `classification_report()` per class |
| FR-13 | Data exploration | Print class distribution, feature statistics |
| FR-14 | Visualize confusion matrix | Use `seaborn.heatmap()` for a rendered matrix |
| FR-15 | Test a custom input | Manually input 4 measurements, get species prediction |

---

## 8. Full Implementation Blueprint

```python
# classifier.py
# Project 2: Data Classification Using AI
# DecodeLabs Industrial Training | Batch 2026

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)


# ─────────────────────────────────────────────
# PHASE 1: INPUT — Load & Explore
# ─────────────────────────────────────────────

def load_and_explore():
    iris = load_iris()
    X, y = iris.data, iris.target

    print("=" * 50)
    print("  IRIS DATASET — RECONNAISSANCE")
    print("=" * 50)
    print(f"  Samples:    {X.shape[0]}")
    print(f"  Features:   {X.shape[1]}")
    print(f"  Classes:    {list(iris.target_names)}")
    print(f"  Features:   {list(iris.feature_names)}")
    print(f"\n  First 5 rows:")
    for i in range(5):
        print(f"  {X[i]} → {iris.target_names[y[i]]}")
    print()

    return X, y, iris.target_names, iris.feature_names


# ─────────────────────────────────────────────
# PHASE 1: INPUT — Scale Features
# ─────────────────────────────────────────────

def prepare_data(X, y):
    # Split FIRST, then scale — prevents data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        shuffle=True          # critical: Iris is sorted by class
    )

    # Fit scaler ONLY on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)    # never fit_transform on test

    print(f"  Train set: {X_train_scaled.shape[0]} samples")
    print(f"  Test set:  {X_test_scaled.shape[0]} samples")
    print()

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ─────────────────────────────────────────────
# PHASE 2: PROCESS — Train KNN
# ─────────────────────────────────────────────

def train_model(X_train, y_train, k=5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    print(f"  Model trained. K={k}. Training samples memorized: {len(y_train)}")
    print()
    return model


# ─────────────────────────────────────────────
# PHASE 3: OUTPUT — Evaluate
# ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, class_names):
    predictions = model.predict(X_test)

    acc    = accuracy_score(y_test, predictions)
    f1     = f1_score(y_test, predictions, average='weighted')
    cm     = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=class_names)

    print("=" * 50)
    print("  OUTPUT VALIDATION")
    print("=" * 50)
    print(f"  Accuracy:  {acc:.4f}  ← surface metric only")
    print(f"  F1 Score:  {f1:.4f}  ← the real diagnostic")
    print()
    print("  CONFUSION MATRIX:")
    print(f"  Classes: {list(class_names)}")
    print(cm)
    print()
    print("  CLASSIFICATION REPORT (per class):")
    print(report)

    return predictions


# ─────────────────────────────────────────────
# STRETCH: K Elbow Experiment
# ─────────────────────────────────────────────

def find_optimal_k(X_train, X_test, y_train, y_test, k_range=range(1, 21)):
    print("=" * 50)
    print("  K TUNING EXPERIMENT")
    print("=" * 50)
    error_rates = []
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error = 1 - accuracy_score(y_test, preds)
        error_rates.append(error)
        print(f"  K={k:3d} | Error Rate: {error:.4f} {'◄ elbow?' if error == min(error_rates) else ''}")

    optimal_k = k_range[error_rates.index(min(error_rates))]
    print(f"\n  Optimal K: {optimal_k} (lowest error rate: {min(error_rates):.4f})")
    print()
    return optimal_k


# ─────────────────────────────────────────────
# STRETCH: Predict a Custom Sample
# ─────────────────────────────────────────────

def predict_custom(model, scaler, class_names):
    print("=" * 50)
    print("  CUSTOM PREDICTION")
    print("=" * 50)
    # A known Setosa sample: sepal_l=5.1, sepal_w=3.5, petal_l=1.4, petal_w=0.2
    sample = np.array([[5.1, 3.5, 1.4, 0.2]])
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)
    proba = model.predict_proba(sample_scaled)

    print(f"  Input:      sepal_l=5.1, sepal_w=3.5, petal_l=1.4, petal_w=0.2")
    print(f"  Prediction: {class_names[prediction[0]]}")
    print(f"  Confidence: {dict(zip(class_names, proba[0].round(3)))}")
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # Phase 1: Input
    X, y, class_names, feature_names = load_and_explore()
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)

    # Stretch: Find optimal K before committing
    optimal_k = find_optimal_k(X_train, X_test, y_train, y_test)

    # Phase 2: Process — Train with K=5 (per spec) or optimal K
    model = train_model(X_train, y_train, k=5)

    # Phase 3: Output — Full evaluation
    predictions = evaluate(model, X_test, y_test, class_names)

    # Stretch: Custom prediction
    predict_custom(model, scaler, class_names)


if __name__ == '__main__':
    main()
```

---

## 9. Critical Pitfalls to Avoid

### Pitfall 1: Scaling After Splitting (Data Leakage)
```python
# WRONG — leaks test distribution into scaler
scaler.fit_transform(X)                       # fits on ALL data including test
X_train, X_test = train_test_split(X_scaled)

# CORRECT — scaler never sees test data
X_train, X_test = train_test_split(X)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)     # transform only
```

### Pitfall 2: Not Shuffling the Iris Dataset
```python
# WRONG — test set will be 100% Virginica
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# CORRECT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
```

### Pitfall 3: Reporting Only Accuracy
```python
# INSUFFICIENT
print(f"Accuracy: {accuracy_score(y_test, predictions)}")

# COMPLETE
print(classification_report(y_test, predictions, target_names=class_names))
print(confusion_matrix(y_test, predictions))
print(f"F1: {f1_score(y_test, predictions, average='weighted')}")
```

### Pitfall 4: K=1 in Production
K=1 memorizes noise. It will achieve near-100% accuracy on training data and perform poorly on anything new. Always validate on the test set with multiple K values.

---

## 10. File Structure

```
project_2/
├── classifier.py        # Main pipeline
├── requirements.txt     # Dependencies
└── README.md            # Description, setup, sample output
```

```
# requirements.txt
scikit-learn>=1.3.0
numpy>=1.24.0
```

For visualization (stretch):
```
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 11. Acceptance Criteria

| # | Test | Expected Result |
|---|------|-----------------|
| 1 | Dataset loads correctly | 150 samples, 4 features, 3 classes |
| 2 | Scaler fitted on train only | No data leakage from test set |
| 3 | Data shuffled before split | Test set contains all 3 classes |
| 4 | Split ratio | ~120 train / ~30 test |
| 5 | Model trained | `KNeighborsClassifier(n_neighbors=5).fit(...)` |
| 6 | Predictions generated | Array of 30 predicted class labels |
| 7 | Accuracy printed | ~95-97% expected on Iris with K=5 |
| 8 | Confusion matrix printed | 3×3 matrix with labelled classes |
| 9 | F1 score printed | Weighted F1 matching accuracy range |
| 10 | Code runs cleanly | `python classifier.py` no errors |

---

## 12. Evaluation Metrics Explained

### Confusion Matrix (3-Class)

For Iris, you expect most errors on the Versicolor/Virginica boundary since their petals overlap in measurement space. Setosa is completely separable and should have zero misclassifications.

```
Predicted:      Setosa   Versicolor   Virginica
Actual Setosa  [  10   |     0      |     0    ]   ← perfect
   Versicolor  [   0   |     9      |     1    ]   ← 1 confused with Virginica
    Virginica  [   0   |     0      |    10    ]   ← perfect
```

### F1 Score Interpretation

- F1 = 1.0 → Perfect precision and recall
- F1 = 0.95-0.99 → Excellent, expected range for KNN on Iris
- F1 < 0.90 → Something is wrong — check scaling, check shuffle

The brief frames it as a precision/recall balance:
- **Precision** matters in **spam filtering** — you don't want to classify legitimate emails as spam.
- **Recall** matters in **medical diagnosis** — you don't want to miss a positive case.
- **F1** is the balance point, the harmonic mean that collapses both into one number.

---

## 13. The Conceptual Bridge (Where This Goes Next)

The brief's final slide is explicit: this project is a stepping stone from tabular data classification to Computer Vision with Deep Learning and CNNs.

```
Project 2: 4 numerical features → KNN → 3 species
     ↓         (tabular → label)

Project 3+: 28×28 = 784 pixel features → CNN → 10 digits
     ↓         (image tensor → label)
```

The IPO skeleton is identical. What changes is the input representation and the model architecture. Everything you learn here — scaling, splitting, validation metrics, overfitting vs underfitting — carries forward directly into neural network training.

---

## 14. Stretch Goals (Portfolio Differentiation)

**Level 1 — Algorithm Comparison**
Train Logistic Regression and a Decision Tree on the same data. Compare their F1 scores and confusion matrices against KNN. Write a one-paragraph analysis of which performs better and why.

**Level 2 — Visualization**
Plot a seaborn heatmap of the confusion matrix. Plot error rate vs K value (the elbow curve). Plot a 2D scatter of petal length vs petal width colored by class — visually confirm the separability structure.

**Level 3 — Interactive Classifier**
Build a CLI loop where the user enters 4 measurements and the model returns the predicted species and its confidence probability (`model.predict_proba()`).

**Level 4 — Cross-Validation**
Replace the single train-test split with 5-fold cross-validation (`cross_val_score`). Report mean and standard deviation of accuracy across folds. This is the production-grade evaluation method — a single split is statistically fragile.

---

## 15. Dependencies & Setup

```bash
pip install scikit-learn numpy matplotlib seaborn
python classifier.py
```

Expected runtime: under 1 second on any modern CPU. KNN on 120 training samples is trivially fast.

---

## 16. Submission Checklist

- [ ] `classifier.py` runs with `python classifier.py`
- [ ] Iris dataset loaded via `sklearn.datasets.load_iris()`
- [ ] `StandardScaler` applied (fit on train, transform on test)
- [ ] 80/20 split with `shuffle=True` and `random_state=42`
- [ ] `KNeighborsClassifier(n_neighbors=5)` used
- [ ] Accuracy, Confusion Matrix, AND F1 score all printed
- [ ] `README.md` with setup instructions and sample output
- [ ] Submitted to DecodeLabs for quality verification
