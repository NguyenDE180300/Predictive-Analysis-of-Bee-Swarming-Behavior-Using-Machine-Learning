from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 42
SPLITS = ("Train", "Val", "Test")
META_COLUMNS = {"file_name", "category", "subcategory"}


def make_models() -> dict[str, object]:
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "Gaussian NB": make_pipeline(StandardScaler(), GaussianNB()),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
    }


def load_split(directory: Path, split: str, expected_features: list[str] | None = None):
    path = directory / f"{split}_mfcc_features.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split CSV: {path}")
    frame = pd.read_csv(path)
    if "category" not in frame:
        raise ValueError(f"No 'category' target column in {path}")
    features = [c for c in frame.columns if c not in META_COLUMNS]
    if not features or not all(pd.api.types.is_numeric_dtype(frame[c]) for c in features):
        raise ValueError(f"Expected numeric MFCC columns in {path}")
    if expected_features is not None and features != expected_features:
        raise ValueError(f"MFCC feature columns differ in {path}")
    if frame[features].isna().any().any():
        raise ValueError(f"Missing MFCC values in {path}")
    return frame, features


def verify_recording_splits(frames: dict[str, pd.DataFrame], dataset: str) -> None:
    if not all("subcategory" in frame.columns for frame in frames.values()):
        return
    groups = {name: set(frame.subcategory.dropna().astype(str)) for name, frame in frames.items()}
    for left, right in (("Train", "Val"), ("Train", "Test"), ("Val", "Test")):
        overlap = groups[left] & groups[right]
        if overlap:
            raise ValueError(
                f"Recording-level leakage in {dataset}: {left}/{right} share {len(overlap)} subcategories; "
                f"examples: {sorted(overlap)[:3]}"
            )


def evaluate(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float | int]:
    pred = model.predict(x)
    metrics: dict[str, float | int] = {
        "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)
        metrics["roc_auc"] = float(roc_auc_score(y, scores[:, 1]))
    elif hasattr(model, "decision_function"):
        metrics["roc_auc"] = float(roc_auc_score(y, model.decision_function(x)))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def run_dataset(directory: Path) -> tuple[list[dict], dict]:
    split_frames: dict[str, pd.DataFrame] = {}
    split_data = {}
    features: list[str] | None = None
    for split in SPLITS:
        frame, features = load_split(directory, split, features)
        split_frames[split] = frame
        split_data[split] = (frame[features], frame.category.astype(str))
    verify_recording_splits(split_frames, directory.name)

    x_train, y_train = split_data["Train"]
    x_val, y_val = split_data["Val"]
    x_test, y_test = split_data["Test"]
    classes = sorted(y_train.unique())
    if len(classes) != 2:
        raise ValueError(f"Expected binary labels in {directory.name}, found {classes}")
    for split, (_, labels) in split_data.items():
        if set(labels.unique()) != set(classes):
            raise ValueError(f"Class set mismatch in {directory.name}/{split}")

    result_rows = []
    val_scores = {}
    for name, model in make_models().items():
        model.fit(x_train, y_train)
        val_metrics = evaluate(model, x_val, y_val)
        test_metrics = evaluate(model, x_test, y_test)
        val_scores[name] = val_metrics["f1_macro"]
        for split, metrics in (("Val", val_metrics), ("Test", test_metrics)):
            result_rows.append({"dataset": directory.name, "model": name, "split": split, **metrics})

    best_model = max(val_scores, key=val_scores.get)
    test_row = next(r for r in result_rows if r["model"] == best_model and r["split"] == "Test")
    summary = {
        "dataset": directory.name,
        "train_rows": len(x_train),
        "validation_rows": len(x_val),
        "test_rows": len(x_test),
        "recording_group_overlap": False,
        "labels": classes,
        "feature_count": len(features),
        "selected_by": "validation macro-F1",
        "validation_selected_model": best_model,
        "validation_macro_f1": val_scores[best_model],
        "held_out_test_metrics": test_row,
    }
    return result_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate reproducible MFCC audio-classification baselines")
    parser.add_argument("--data-root", type=Path, default=Path("Training/MFCC"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/reproducible"))
    args = parser.parse_args()
    datasets = sorted(args.data_root.glob("mfcc_features_*"))
    if not datasets:
        raise FileNotFoundError(f"No mfcc_features_* datasets found under {args.data_root}")

    all_rows, summaries = [], []
    for directory in datasets:
        rows, summary = run_dataset(directory)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"{directory.name}: selected {summary['validation_selected_model']} by validation macro-F1 "
            f"({summary['validation_macro_f1']:.4f}); held-out test accuracy="
            f"{summary['held_out_test_metrics']['accuracy']:.4f}, "
            f"macro-F1={summary['held_out_test_metrics']['f1_macro']:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(args.output_dir / "mfcc_baseline_metrics.csv", index=False, float_format="%.6f")
    (args.output_dir / "mfcc_baseline_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote reproducible metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
