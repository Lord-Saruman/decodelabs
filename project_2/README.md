# 🔬 Iris Classifier — Supervised ML Pipeline

### From Labeled Data to Learned Intelligence. KNN on the Most Famous Dataset in Machine Learning History.

> **DecodeLabs Industrial Training** · AI Track · Batch 2026 · Project 2

---

## 🧠 The Paradigm Shift

Project 1 was deterministic: you wrote the rules, the machine followed them. Project 2 is the pivot. **You don't write the rules anymore.** You give the machine history — 150 labeled flower measurements — and it derives the logic itself.

This is supervised learning. This is where AI stops being a lookup table and starts being *intelligence*.

| | Project 1 (Heuristic) | Project 2 (Supervised ML) |
|---|---|---|
| Logic source | You write it | **Machine derives it** |
| Decision boundary | Explicit IF/THEN | **Learned from data** |
| Scalability | Breaks at complexity | **Generalizes to unseen data** |
| Transparency | Full white-box | Partially interpretable (KNN is glass-box) |

---

## ⚡ Quick Start

```bash
pip install -r requirements.txt
python classifier.py
```

> **Requirements:** Python 3.9+ · scikit-learn · numpy · matplotlib · seaborn

---

## 🏗️ Architecture — The Full Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    SUPERVISED ML PIPELINE                         │
│                                                                   │
│  ┌──────────────┐   ┌───────────────┐   ┌─────────────────────┐ │
│  │    INPUT     │──▶│    PROCESS    │──▶│      OUTPUT         │ │
│  │              │   │               │   │                     │ │
│  │ 150 samples  │   │ StandardScaler│   │ Accuracy            │ │
│  │ 4 features   │   │ 80/20 Split   │   │ Confusion Matrix    │ │
│  │ 3 classes    │   │ KNN (K=5)     │   │ F1 Score            │ │
│  │              │   │               │   │ Classification Rpt  │ │
│  └──────────────┘   └───────────────┘   └─────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 The Dataset — Iris (Fisher, 1936)

The most studied dataset in machine learning history. 150 flowers. 4 measurements. 3 species. No missing values. Perfectly balanced.

| Property | Value |
|----------|-------|
| Samples | **150** (50 per class) |
| Features | Sepal Length · Sepal Width · Petal Length · Petal Width |
| Classes | 🌸 Setosa · 🌺 Versicolor · 🌻 Virginica |
| Source | `sklearn.datasets.load_iris()` |
| Key Insight | Setosa is completely separable. Versicolor/Virginica overlap. |

---

## 🎯 Why KNN? Why Scaling?

### K-Nearest Neighbors
> *"You are who your neighbors are."*

For a new data point, KNN computes the distance to every training point, finds the K closest, and takes a majority vote. No weights. No gradients. No mystery. The decision logic is fully human-readable — which is exactly why it's the ideal first ML algorithm.

### Why StandardScaler Is Mandatory (Not Optional)

KNN uses Euclidean distance. Without scaling:
- Petal length (range: 1.0 – 6.9) **dominates** the distance calculation
- Sepal width (range: 2.0 – 4.4) becomes **nearly invisible**

`StandardScaler` normalizes all features to mean=0, variance=1 — leveling the playing field.

> ⚠️ **Critical:** Fit the scaler on training data ONLY. Fitting on test data = **data leakage** — your evaluation is invalid.

---

## 🛡️ Pitfalls We Avoid

These aren't theoretical. They're the 4 most common ML pipeline bugs:

| # | Pitfall | What Goes Wrong | How We Handle It |
|---|---------|-----------------|------------------|
| 1 | **Scale before split** | Leaks test statistics into training | Split FIRST, then `fit_transform` on train only |
| 2 | **No shuffle** | Test set = 100% Virginica (dataset is sorted) | `shuffle=True, random_state=42` |
| 3 | **Accuracy only** | 90% accuracy on imbalanced data = useless | Report Confusion Matrix + F1 + Classification Report |
| 4 | **K=1** | Memorizes noise, fails on new data | K-elbow experiment validates optimal K |

---

## 📈 Generated Visualizations

Three publication-ready plots saved to `plots/`:

| Plot | What It Reveals |
|------|----------------|
| **Confusion Matrix Heatmap** | Which species get confused with which — Versicolor/Virginica boundary exposed |
| **K-Elbow Curve** | Error rate vs K (1–20) — identifies the sweet spot between overfitting and underfitting |
| **Feature Scatter** | Petal length vs width — visually confirms Setosa is linearly separable |

---

## 🚀 Features — Everything Implemented

### ✅ Core Pipeline (FR-01 → FR-10)
- Load Iris via scikit-learn
- Data exploration: shape, features, classes, distributions, statistics
- `StandardScaler` — fit on train, transform on test (zero leakage)
- 80/20 split with shuffle and fixed seed
- `KNeighborsClassifier(n_neighbors=5)`
- Accuracy · Confusion Matrix · F1 Score · Full Classification Report

### 🔥 Stretch Goals — All 4 Implemented

| Level | Feature | Detail |
|-------|---------|--------|
| **L1** | Algorithm Comparison | KNN vs Logistic Regression vs Decision Tree — side-by-side F1 scores with analysis |
| **L2** | Visualization Suite | 3 plots: confusion matrix heatmap, K-elbow curve, petal scatter (saved as PNG) |
| **L3** | Interactive Classifier | Enter 4 measurements → get species prediction + confidence per class |
| **L4** | Cross-Validation | 5-fold CV with `Pipeline` (scaler fit independently per fold — no leakage) |

---

## 🖥️ Sample Output

```
============================================================
  PHASE 1: INPUT — DATASET RECONNAISSANCE
============================================================
  Dataset:         Iris (Fisher, 1936)
  Total samples:   150
  Total features:  4
  Classes:         ['setosa', 'versicolor', 'virginica']

  Class Distribution:
           setosa: 50 samples (33%)
       versicolor: 50 samples (33%)
        virginica: 50 samples (33%)

============================================================
  PHASE 3: OUTPUT — EVALUATION
============================================================
  Accuracy:    0.9667  ← surface metric (can be misleading)
  F1 Score:    0.9665  ← the real diagnostic (precision/recall balance)

  CONFUSION MATRIX:
             Predicted →        setosa  versicolor   virginica
  ----------------------------------------------------------
           setosa          10 ✓           0           0
       versicolor           0           9 ✓           0
        virginica           0           1          10 ✓

============================================================
  STRETCH L1: ALGORITHM COMPARISON
============================================================
  Algorithm                 | Accuracy | F1 Score
  --------------------------+----------+---------
  KNN (K=5)                 |   0.9667 |   0.9665
  Logistic Regression       |   0.9667 |   0.9665
  Decision Tree             |   0.9333 |   0.9327
```

---

## 🔗 The Conceptual Bridge

```
Project 1: "hello" ──[exact key match]──▶ "Hi there!"
                     Mechanism: String equality

Project 2: [5.1, 3.5, 1.4, 0.2] ──[Euclidean distance]──▶ "Setosa"
                     Mechanism: Distance in metric space

Project 3: ["Python", "ML"] ──[TF-IDF + Cosine]──▶ "ML Engineer (94%)"
                     Mechanism: Angular alignment in vector space
```

Same IPO skeleton. Different math. That's the architecture of virtually every AI system.

---

<p align="center">
  <strong>From data to decisions. No hand-coded rules. The machine learns.</strong><br>
  <em>DecodeLabs AI Track · Batch 2026</em>
</p>
