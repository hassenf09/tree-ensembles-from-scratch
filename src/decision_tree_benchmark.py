"""
Decision Trees from Scratch & Tree Ensemble Benchmark
-----------------------------------------------------
1. Pure NumPy implementation of Shannon entropy, dataset splitting,
   information gain, and optimal feature selection.
2. Reproducible benchmark comparing Decision Tree, Random Forest, and
   XGBoost classifiers on the scikit-learn Breast Cancer Wisconsin dataset.
3. Saves a 300 DPI matplotlib figure comparing ROC curves and top-10
   normalized feature importances.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# =====================================================================
# Part 1: Pure NumPy Decision Tree Core (Entropy & Information Gain)
# =====================================================================
def compute_entropy(y: np.ndarray) -> float:
    """Compute binary Shannon entropy H(p1) in bits."""
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y == 1)
    if p1 in (0.0, 1.0):
        return 0.0
    return float(-p1 * np.log2(p1) - (1.0 - p1) * np.log2(1.0 - p1))


def split_dataset(
    X: np.ndarray, node_indices: np.ndarray, feature_idx: int, threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Partition node indices into left (<= threshold) and right (> threshold) branches."""
    feature_values = X[node_indices, feature_idx]
    left_mask = feature_values <= threshold
    return node_indices[left_mask], node_indices[~left_mask]


def compute_information_gain(
    X: np.ndarray,
    y: np.ndarray,
    node_indices: np.ndarray,
    feature_idx: int,
    threshold: float = 0.5,
) -> float:
    """Calculate information gain from splitting node_indices on feature_idx."""
    left_idx, right_idx = split_dataset(X, node_indices, feature_idx, threshold)
    if len(left_idx) == 0 or len(right_idx) == 0:
        return 0.0

    parent_entropy = compute_entropy(y[node_indices])
    w_left = len(left_idx) / len(node_indices)
    w_right = len(right_idx) / len(node_indices)

    weighted_child_entropy = w_left * compute_entropy(y[left_idx]) + w_right * compute_entropy(
        y[right_idx]
    )
    return float(parent_entropy - weighted_child_entropy)


def get_best_split(
    X: np.ndarray, y: np.ndarray, node_indices: np.ndarray, threshold: float = 0.5
) -> tuple[int, float]:
    """Identify the feature index maximizing information gain at a node."""
    best_feature = -1
    max_gain = -1.0

    for feature_idx in range(X.shape[1]):
        gain = compute_information_gain(X, y, node_indices, feature_idx, threshold)
        if gain > max_gain:
            max_gain = gain
            best_feature = feature_idx

    return best_feature, max_gain


def run_from_scratch_demo() -> None:
    """Demonstrate entropy and information gain on a synthetic binary dataset."""
    print("=== Part 1: From-Scratch Entropy & Information Gain (Synthetic Data) ===")
    # Columns: [Has_High_Leverage, Positive_Cash_Flow, Audited_Financials]
    X_demo = np.array(
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 1],
            [0, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            [1, 0, 1],
            [0, 1, 0],
        ]
    )
    # Target: 1 = Investment Grade, 0 = High Risk
    y_demo = np.array([0, 0, 1, 1, 1, 0, 0, 1])
    root_indices = np.arange(len(y_demo))

    root_h = compute_entropy(y_demo)
    print(f"Root node entropy: {root_h:.4f} bits")

    feature_names = ["Has_High_Leverage", "Positive_Cash_Flow", "Audited_Financials"]
    for i, name in enumerate(feature_names):
        ig = compute_information_gain(X_demo, y_demo, root_indices, i)
        print(f"  Information Gain ({name:<20}): {ig:.4f}")

    best_idx, best_ig = get_best_split(X_demo, y_demo, root_indices)
    print(f"--> Best root split: {feature_names[best_idx]} (IG = {best_ig:.4f})\n")


# =====================================================================
# Part 2: Benchmark — Decision Tree vs. Random Forest vs. XGBoost
# =====================================================================
def plot_model_comparison(
    fitted_models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    output_path: Path = Path("figures/model_comparison_300dpi.png"),
) -> None:
    """Save a 300 DPI side-by-side figure: ROC curves & top-10 feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_roc, ax_imp) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
    plt.subplots_adjust(wspace=0.35)

    # --- Panel A: ROC Curves ---
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for (name, model), color in zip(fitted_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax_roc.plot(fpr, tpr, color=color, lw=2.0, label=f"{name} (AUC = {auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="#666666", lw=1.0, linestyle="--", label="Random Chance")
    ax_roc.set_title("A. Receiver Operating Characteristic (ROC) Curves", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate", fontsize=10)
    ax_roc.set_xlim([-0.01, 1.0])
    ax_roc.set_ylim([0.0, 1.02])
    ax_roc.grid(True, linestyle=":", alpha=0.6)
    ax_roc.legend(loc="lower right", fontsize=8.5, frameon=True)

    # --- Panel B: Top-10 Feature Importances (RF vs. XGBoost or DT) ---
    rf_key = "Random Forest (200 trees)"
    xgb_key = "XGBoost (200 trees, lr=0.05)"
    dt_key = "Decision Tree (max_depth=4)"

    primary_key = rf_key
    secondary_key = xgb_key if xgb_key in fitted_models else dt_key
    secondary_label = "XGBoost" if xgb_key in fitted_models else "Decision Tree"

    rf_imp = pd.Series(fitted_models[primary_key].feature_importances_, index=feature_names)
    sec_imp = pd.Series(fitted_models[secondary_key].feature_importances_, index=feature_names)

    # Normalize each importance vector to sum to 1 for fair comparison
    rf_imp = rf_imp / rf_imp.sum()
    sec_imp = sec_imp / sec_imp.sum()

    # Select top 10 features ranked by combined mean importance
    combined = (rf_imp + sec_imp) / 2.0
    top_features = combined.nlargest(10).index[::-1]

    y_pos = np.arange(len(top_features))
    bar_height = 0.38

    ax_imp.barh(
        y_pos + bar_height / 2,
        rf_imp.loc[top_features],
        height=bar_height,
        color="#2ca02c",
        label="Random Forest",
    )
    ax_imp.barh(
        y_pos - bar_height / 2,
        sec_imp.loc[top_features],
        height=bar_height,
        color="#d62728" if secondary_label == "XGBoost" else "#1f77b4",
        label=secondary_label,
    )

    ax_imp.set_yticks(y_pos)
    ax_imp.set_yticklabels(top_features, fontsize=8.5)
    ax_imp.set_xlabel("Normalized Feature Importance", fontsize=10)
    ax_imp.set_title(
        f"B. Top 10 Feature Importances (RF vs. {secondary_label})",
        fontsize=11,
        fontweight="bold",
    )
    ax_imp.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax_imp.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Tree Ensemble Benchmark — Breast Cancer Wisconsin Dataset",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 300 DPI comparison chart to: {output_path.resolve()}")


def run_ensemble_benchmark(random_state: int = 42) -> pd.DataFrame:
    """Evaluate single tree vs. bagged and boosted ensembles on public data."""
    print("=== Part 2: Ensemble Benchmark (Breast Cancer Wisconsin Dataset) ===")
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    models: dict[str, object] = {
        "Decision Tree (max_depth=4)": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=random_state
        ),
        "Random Forest (200 trees)": RandomForestClassifier(
            n_estimators=200,
            criterion="entropy",
            max_depth=6,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost (200 trees, lr=0.05)"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
        )
    else:
        print("Note: 'xgboost' not installed; skipping XGBoost model.\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = []
    fitted_models: dict[str, object] = {}

    for name, model in models.items():
        cv_scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc"]
        )
        model.fit(X_train, y_train)
        fitted_models[name] = model

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "CV Accuracy (mean)": round(float(np.mean(cv_scores["test_accuracy"])), 4),
                "CV ROC-AUC (mean)": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "Test Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Test F1": round(float(f1_score(y_test, y_pred)), 4),
                "Test ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))

    plot_model_comparison(
        fitted_models=fitted_models,
        X_test=X_test,
        y_test=y_test,
        feature_names=list(X.columns),
    )
    return df_results


if __name__ == "__main__":
    run_from_scratch_demo()
    run_ensemble_benchmark()
