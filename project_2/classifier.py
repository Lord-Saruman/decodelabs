# classifier.py
# Project 2: Data Classification Using AI
# DecodeLabs Industrial Training | AI Track | Batch 2026
#
# Pipeline: Load → Scale → Split → Train → Predict → Validate
# Algorithm: K-Nearest Neighbors (KNN) on the Iris dataset
# Evaluation: Accuracy + Confusion Matrix + F1 Score + Classification Report

import os
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — saves to file, no GUI needed
import matplotlib.pyplot as plt
import seaborn as sns


# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────

RANDOM_STATE = 42
TEST_SIZE = 0.2
DEFAULT_K = 5
K_RANGE = range(1, 21)
CV_FOLDS = 5
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: Load & Explore (FR-01, FR-02, FR-13)
# ──────────────────────────────────────────────

def load_and_explore():
    """Load the Iris dataset and print a full reconnaissance summary.

    Returns:
        X: Feature matrix (150, 4)
        y: Target vector (150,)
        class_names: Array of species names
        feature_names: Array of feature names
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names
    feature_names = iris.feature_names

    print("\n" + "=" * 60)
    print("  PHASE 1: INPUT — DATASET RECONNAISSANCE")
    print("=" * 60)
    print(f"  Dataset:         Iris (Fisher, 1936)")
    print(f"  Total samples:   {X.shape[0]}")
    print(f"  Total features:  {X.shape[1]}")
    print(f"  Classes:         {list(class_names)}")
    print(f"  Feature names:   {list(feature_names)}")

    # Class distribution (FR-13)
    print(f"\n  Class Distribution:")
    for i, name in enumerate(class_names):
        count = np.sum(y == i)
        print(f"    {name:>15s}: {count} samples ({count/len(y)*100:.0f}%)")

    # Feature statistics (FR-13)
    print(f"\n  Feature Statistics:")
    print(f"    {'Feature':<25s} {'Min':>6s} {'Max':>6s} {'Mean':>7s} {'Std':>7s}")
    print(f"    {'-'*25} {'-'*6} {'-'*6} {'-'*7} {'-'*7}")
    for i, name in enumerate(feature_names):
        col = X[:, i]
        print(f"    {name:<25s} {col.min():6.1f} {col.max():6.1f} {col.mean():7.2f} {col.std():7.2f}")

    # First 5 rows (FR-02)
    print(f"\n  First 5 Samples:")
    for i in range(5):
        print(f"    {X[i]} → {class_names[y[i]]}")

    print()
    return X, y, class_names, feature_names


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: Split & Scale (FR-03, FR-04)
# ──────────────────────────────────────────────

def prepare_data(X, y):
    """Split data 80/20 with shuffling, then apply StandardScaler.

    Critical: Split FIRST, then scale. Fitting scaler on test data = data leakage.

    Args:
        X: Full feature matrix
        y: Full target vector

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    print("=" * 60)
    print("  PHASE 1: INPUT — DATA PREPARATION")
    print("=" * 60)

    # Split with shuffling (FR-04) — Iris is sorted by class, shuffle is critical
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    # Scale features (FR-03) — fit ONLY on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
    X_test_scaled = scaler.transform(X_test)          # transform ONLY — never fit on test

    print(f"  Train set:  {X_train_scaled.shape[0]} samples")
    print(f"  Test set:   {X_test_scaled.shape[0]} samples")
    print(f"  Scaler:     StandardScaler (mean=0, var=1)")
    print(f"  Leakage:    None — scaler fitted on train only")

    # Verify test set has all 3 classes
    test_classes = np.unique(y_test)
    print(f"  Test classes: {list(test_classes)} ({'All 3 present ✓' if len(test_classes) == 3 else 'WARNING: missing classes!'})")
    print()

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: Train KNN (FR-05, FR-06)
# ──────────────────────────────────────────────

def train_model(X_train, y_train, k=DEFAULT_K):
    """Train a K-Nearest Neighbors classifier.

    KNN has no real 'training' — it memorizes the training set.
    At prediction time, it computes distances to all training points.

    Args:
        X_train: Scaled training features
        y_train: Training labels
        k: Number of neighbors

    Returns:
        Trained KNeighborsClassifier model
    """
    print("=" * 60)
    print("  PHASE 2: PROCESS — TRAINING")
    print("=" * 60)

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    print(f"  Algorithm:       K-Nearest Neighbors")
    print(f"  K value:         {k}")
    print(f"  Training points: {len(y_train)} (memorized)")
    print(f"  Distance metric: Euclidean (default)")
    print()

    return model


# ──────────────────────────────────────────────
#  PHASE 3 — OUTPUT: Evaluate (FR-07 to FR-10, FR-12)
# ──────────────────────────────────────────────

def evaluate(model, X_test, y_test, class_names):
    """Generate predictions and evaluate with multiple metrics.

    Accuracy alone is insufficient (the 'accuracy mirage').
    We report Confusion Matrix + F1 Score + full Classification Report.

    Args:
        model: Trained classifier
        X_test: Scaled test features
        y_test: True test labels
        class_names: Species name array

    Returns:
        predictions: Array of predicted labels
    """
    # FR-07: Generate predictions
    predictions = model.predict(X_test)

    # Compute metrics
    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='weighted')
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=class_names)

    print("=" * 60)
    print("  PHASE 3: OUTPUT — EVALUATION")
    print("=" * 60)

    # FR-08: Accuracy
    print(f"  Accuracy:    {acc:.4f}  ← surface metric (can be misleading)")

    # FR-10: F1 Score
    print(f"  F1 Score:    {f1:.4f}  ← the real diagnostic (precision/recall balance)")
    print()

    # FR-09: Confusion Matrix
    print("  CONFUSION MATRIX:")
    print(f"  Classes: {list(class_names)}")
    # Pretty-print with labels
    header = "  {:>15s}".format("Predicted →")
    for name in class_names:
        header += f"  {name:>12s}"
    print(header)
    print("  " + "-" * (15 + 14 * len(class_names)))
    for i, name in enumerate(class_names):
        row = f"  {name:>15s}"
        for j in range(len(class_names)):
            marker = " ✓" if i == j else ""
            row += f"  {cm[i][j]:>10d}{marker}"
        print(row)
    print()

    # FR-12: Full classification report
    print("  CLASSIFICATION REPORT (per class):")
    print(report)

    return predictions


# ──────────────────────────────────────────────
#  STRETCH L1 — Algorithm Comparison
# ──────────────────────────────────────────────

def compare_algorithms(X_train, X_test, y_train, y_test, class_names):
    """Compare KNN vs Logistic Regression vs Decision Tree on the same split.

    Demonstrates that different algorithms have different strengths.
    """
    print("=" * 60)
    print("  STRETCH L1: ALGORITHM COMPARISON")
    print("=" * 60)

    algorithms = {
        'KNN (K=5)': KNeighborsClassifier(n_neighbors=DEFAULT_K),
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
    }

    print(f"\n  {'Algorithm':<25s} | {'Accuracy':>8s} | {'F1 Score':>8s}")
    print(f"  {'-'*25}-+-{'-'*8}-+-{'-'*8}")

    results = {}
    for name, algo in algorithms.items():
        algo.fit(X_train, y_train)
        preds = algo.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average='weighted')
        results[name] = {'accuracy': acc, 'f1': f1}
        print(f"  {name:<25s} | {acc:>8.4f} | {f1:>8.4f}")

    # Analysis paragraph
    best = max(results, key=lambda x: results[x]['f1'])
    print(f"\n  Analysis: {best} achieves the highest F1 score on this split.")
    print("  KNN and Logistic Regression typically perform similarly on Iris due to")
    print("  its well-separated clusters. Decision Trees can overfit to training data")
    print("  since they create axis-aligned splits that may not generalize as well.")
    print("  On larger, noisier datasets the gap between algorithms widens significantly.")
    print()


# ──────────────────────────────────────────────
#  STRETCH L2 — Visualization: Confusion Matrix Heatmap
# ──────────────────────────────────────────────

def plot_confusion_matrix(y_test, predictions, class_names):
    """Render a seaborn heatmap of the confusion matrix and save as PNG."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8},
        ax=ax,
    )
    ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix — KNN (K=5) on Iris', fontsize=14, fontweight='bold')
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Plot saved] {path}")


# ──────────────────────────────────────────────
#  STRETCH L2 — Visualization: K Elbow Curve (FR-11)
# ──────────────────────────────────────────────

def plot_k_elbow(X_train, X_test, y_train, y_test):
    """Test K from 1 to 20, plot error rate vs K, identify the elbow.

    Returns:
        optimal_k: The K value with the lowest error rate.
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  STRETCH L2 / FR-11: K TUNING EXPERIMENT")
    print("=" * 60)

    error_rates = []
    for k in K_RANGE:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error = 1 - accuracy_score(y_test, preds)
        error_rates.append(error)
        marker = " ◄── best" if error == min(error_rates) and k > 1 else ""
        print(f"    K={k:3d}  |  Error Rate: {error:.4f}{marker}")

    optimal_k = list(K_RANGE)[error_rates.index(min(error_rates))]
    print(f"\n  Optimal K: {optimal_k} (lowest error: {min(error_rates):.4f})")
    print(f"  PRD spec:  K=5 (will use K=5 for final model)")
    print()

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(list(K_RANGE), error_rates, 'b-o', linewidth=2, markersize=6, label='Error Rate')
    ax.axvline(x=optimal_k, color='r', linestyle='--', alpha=0.7, label=f'Optimal K={optimal_k}')
    ax.axvline(x=DEFAULT_K, color='g', linestyle='--', alpha=0.7, label=f'PRD K={DEFAULT_K}')
    ax.set_xlabel('K (Number of Neighbors)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Error Rate (1 - Accuracy)', fontsize=12, fontweight='bold')
    ax.set_title('K-Elbow Curve — Finding Optimal K for KNN', fontsize=14, fontweight='bold')
    ax.set_xticks(list(K_RANGE))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, 'k_elbow_curve.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Plot saved] {path}")
    print()

    return optimal_k


# ──────────────────────────────────────────────
#  STRETCH L2 — Visualization: Feature Scatter Plot
# ──────────────────────────────────────────────

def plot_feature_scatter(X, y, class_names, feature_names):
    """Plot petal length vs petal width colored by species.

    This visualizes the separability structure:
    - Setosa is completely separable
    - Versicolor and Virginica overlap
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#2196F3', '#FF9800', '#4CAF50']
    markers = ['o', 's', '^']

    for i, name in enumerate(class_names):
        mask = y == i
        ax.scatter(
            X[mask, 2],  # Petal length (feature index 2)
            X[mask, 3],  # Petal width (feature index 3)
            c=colors[i],
            marker=markers[i],
            label=name,
            alpha=0.8,
            edgecolors='black',
            linewidth=0.5,
            s=80,
        )

    ax.set_xlabel(feature_names[2].title(), fontsize=12, fontweight='bold')
    ax.set_ylabel(feature_names[3].title(), fontsize=12, fontweight='bold')
    ax.set_title('Iris Feature Space — Petal Length vs Petal Width', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, title='Species', title_fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, 'feature_scatter.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Plot saved] {path}")
    print()


# ──────────────────────────────────────────────
#  STRETCH L3 — Interactive CLI Classifier (FR-15)
# ──────────────────────────────────────────────

def interactive_predict(model, scaler, class_names):
    """Interactive loop: user enters 4 measurements, gets species prediction.

    Includes a demo prediction first, then enters the interactive loop.
    """
    print("=" * 60)
    print("  STRETCH L3: INTERACTIVE CLASSIFIER")
    print("=" * 60)

    # Demo prediction with a known Setosa sample
    demo_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
    demo_scaled = scaler.transform(demo_sample)
    demo_pred = model.predict(demo_scaled)
    demo_proba = model.predict_proba(demo_scaled)

    print(f"\n  Demo prediction (known Setosa sample):")
    print(f"    Input:      sepal_l=5.1, sepal_w=3.5, petal_l=1.4, petal_w=0.2")
    print(f"    Prediction: {class_names[demo_pred[0]]}")
    print(f"    Confidence: ", end="")
    for i, name in enumerate(class_names):
        print(f"{name}={demo_proba[0][i]:.1%}  ", end="")
    print("\n")

    # Interactive loop
    print("  Enter 4 measurements to classify a flower.")
    print("  Format: sepal_length sepal_width petal_length petal_width")
    print("  Type 'exit' to quit.\n")

    while True:
        raw = input("  Measurements: ").strip()

        if raw.lower() == 'exit':
            print("  Interactive classifier closed.\n")
            break

        # Parse and validate input
        try:
            values = [float(v) for v in raw.replace(',', ' ').split()]
            if len(values) != 4:
                print("  Error: Please enter exactly 4 numeric values.\n")
                continue
        except ValueError:
            print("  Error: Invalid input. Enter 4 numbers separated by spaces.\n")
            continue

        # Predict
        sample = np.array([values])
        sample_scaled = scaler.transform(sample)
        prediction = model.predict(sample_scaled)
        proba = model.predict_proba(sample_scaled)

        print(f"  → Prediction: {class_names[prediction[0]]}")
        print(f"    Confidence: ", end="")
        for i, name in enumerate(class_names):
            print(f"{name}={proba[0][i]:.1%}  ", end="")
        print("\n")


# ──────────────────────────────────────────────
#  STRETCH L4 — Cross-Validation
# ──────────────────────────────────────────────

def cross_validate(X, y, k=DEFAULT_K):
    """Run 5-fold cross-validation using a Pipeline to prevent data leakage.

    Pipeline chains StandardScaler + KNN so scaling is done independently
    within each fold — no information leaks from test fold to train fold.

    Args:
        X: Raw (unscaled) feature matrix
        y: Target vector
        k: Number of neighbors
    """
    print("=" * 60)
    print("  STRETCH L4: 5-FOLD CROSS-VALIDATION")
    print("=" * 60)

    # Pipeline ensures scaler is fit independently per fold
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k)),
    ])

    scores = cross_val_score(pipeline, X, y, cv=CV_FOLDS, scoring='accuracy')

    print(f"\n  Pipeline:  StandardScaler → KNN (K={k})")
    print(f"  Folds:     {CV_FOLDS}")
    print(f"\n  Per-fold accuracy:")
    for i, score in enumerate(scores):
        print(f"    Fold {i+1}: {score:.4f}")

    print(f"\n  Mean accuracy:  {scores.mean():.4f}")
    print(f"  Std deviation:  ±{scores.std():.4f}")
    print(f"\n  Interpretation: The model generalizes consistently across folds.")
    print(f"  A single 80/20 split is statistically fragile — CV gives a robust estimate.")
    print()


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────

def main():
    """Orchestrate the full ML pipeline: Input → Process → Output + Stretch Goals."""

    # ── Phase 1: Input ──────────────────────────
    X, y, class_names, feature_names = load_and_explore()
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)

    # ── Stretch L2: K-Elbow experiment ──────────
    optimal_k = plot_k_elbow(X_train, X_test, y_train, y_test)

    # ── Phase 2: Process — Train with K=5 ──────
    model = train_model(X_train, y_train, k=DEFAULT_K)

    # ── Phase 3: Output — Full evaluation ───────
    predictions = evaluate(model, X_test, y_test, class_names)

    # ── Stretch L2: Visualizations ──────────────
    print("=" * 60)
    print("  STRETCH L2: GENERATING VISUALIZATIONS")
    print("=" * 60)
    plot_confusion_matrix(y_test, predictions, class_names)
    plot_feature_scatter(X, y, class_names, feature_names)

    # ── Stretch L1: Algorithm comparison ────────
    compare_algorithms(X_train, X_test, y_train, y_test, class_names)

    # ── Stretch L4: Cross-validation ────────────
    cross_validate(X, y, k=DEFAULT_K)

    # ── Stretch L3: Interactive classifier ──────
    interactive_predict(model, scaler, class_names)


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

if __name__ == '__main__':
    main()
