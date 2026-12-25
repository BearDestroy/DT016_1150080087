import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class SimpleRFDetector:

    def __init__(self, n_estimators=100, max_depth=10, min_samples_leaf=20, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            min_samples_leaf=int(min_samples_leaf),
            class_weight="balanced",
            random_state=int(random_state),
            n_jobs=-1,
        )

    def fit(self, X_train, y_train, sample_weight=None):
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X, threshold=0.50):
        probs = self.predict_proba(X)
        return (probs >= float(threshold)).astype(int)

    @property
    def feature_importances(self):
        return self.model.feature_importances_


def build_baseline_models(seed=42):
    return {
        "Random Forest": SimpleRFDetector(n_estimators=100, max_depth=10, min_samples_leaf=20, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=20, class_weight="balanced", random_state=seed
        ),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed),
        ),
    }


def find_optimal_threshold(y_val, p_val):
    best_tau = 0.50
    best_f1 = -1.0
    for tau in np.linspace(0.10, 0.90, 81):
        preds = (p_val >= float(tau)).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_tau = float(round(float(tau), 2))
    return best_tau


def get_attack_proba(estimator, X):
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        if probs.ndim == 2:
            return probs[:, 1]
        return probs
    return estimator.predict(X).astype(float)


def compute_basic_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp) / float(max(1, fp + tn))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_ai_alert(
    dataset_name,
    wave_name,
    X_wave,
    p_ddos,
    feature_names,
    detector,
    X_benign_ref,
    threshold_used=0.50,
):
    flagged_mask = p_ddos >= float(threshold_used)
    flagged_count = int(np.sum(flagged_mask))
    total_count = int(len(p_ddos))

    importances = detector.feature_importances
    top_idx = np.argsort(importances)[::-1][:5]
    X_focus = X_wave[flagged_mask] if flagged_count > 0 else X_wave

    top_5 = []
    for idx in top_idx:
        top_5.append(
            {
                "feature": feature_names[idx],
                "importance": round(float(importances[idx]), 4),
                "flagged_mean": round(float(np.mean(X_focus[:, idx])), 2),
                "benign_2017_mean": round(float(np.mean(X_benign_ref[:, idx])), 2),
            }
        )

    return {
        "dataset": dataset_name,
        "wave": wave_name,
        "cube_cell": "Adapt - System - Technical",
        "flagged_flows": flagged_count,
        "total_flows": total_count,
        "flagged_ratio": round(flagged_count / max(1, total_count), 4),
        "threshold_used": float(threshold_used),
        "top_5_features": top_5,
    }


def adapt_detector(X_train_2017, y_train_2017, X_wave1, y_wave1, sample_size=2500, seed=42):
    rng = np.random.default_rng(seed)

    idx17_b = np.where(y_train_2017 == 0)[0]
    idx17_a = np.where(y_train_2017 == 1)[0]
    n_b17 = min(5000, len(idx17_b))
    n_a17 = min(5000, len(idx17_a))
    sel17 = np.concatenate(
        [
            rng.choice(idx17_b, size=n_b17, replace=False),
            rng.choice(idx17_a, size=n_a17, replace=False),
        ]
    )

    idx_w1_b = np.where(y_wave1 == 0)[0]
    idx_w1_a = np.where(y_wave1 == 1)[0]
    half = int(sample_size) // 2
    n_bw1 = min(half, len(idx_w1_b))
    n_aw1 = min(int(sample_size) - n_bw1, len(idx_w1_a))
    sel_w1 = np.concatenate(
        [
            rng.choice(idx_w1_b, size=n_bw1, replace=False),
            rng.choice(idx_w1_a, size=n_aw1, replace=False),
        ]
    )


    n_tr_w1 = max(100, int(0.8 * len(sel_w1)))
    perm_w1 = rng.permutation(sel_w1)
    w1_tr_idx, w1_va_idx = perm_w1[:n_tr_w1], perm_w1[n_tr_w1:]

    X_mix = np.vstack([X_train_2017[sel17], X_wave1[w1_tr_idx]])
    y_mix = np.concatenate([y_train_2017[sel17], y_wave1[w1_tr_idx]])
    weights = np.concatenate(
        [
            np.ones(len(sel17), dtype=float),
            np.full(len(w1_tr_idx), 3.0, dtype=float),
        ]
    )

    adapted = SimpleRFDetector(n_estimators=100, max_depth=10, min_samples_leaf=20, random_state=seed)
    adapted.fit(X_mix, y_mix, sample_weight=weights)

    if len(w1_va_idx) >= 50 and len(np.unique(y_wave1[w1_va_idx])) == 2:
        tau_adapt = find_optimal_threshold(y_wave1[w1_va_idx], adapted.predict_proba(X_wave1[w1_va_idx]))
    else:
        tau_adapt = 0.50
    return adapted, tau_adapt
