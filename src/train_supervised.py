from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from preprocessing import EmailPreprocessor
from distilbert_features import DistilBertFeatureExtractor
from feature_fusion import FeatureFusion
from pipeline import load_dataset, run_full_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True, help="CSV yol")
    p.add_argument("--text_col", type=str, default="text")
    p.add_argument("--label_col", type=str, default="label")
    p.add_argument("--bert_model", type=str, default="distilbert-base-uncased")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--bert_batch_size", type=int, default=32)
    p.add_argument(
        "--classifier",
        choices=["logreg", "hgb", "extratrees"],
        default="logreg",
        help="Supervised model tipi",
    )
    p.add_argument(
        "--threshold_metric",
        choices=["f1", "balanced99"],
        default="f1",
        help=(
            "f1: validasyonda F1'i maksimize eder. "
            "balanced99: precision ve recall 0.99'a en yakin threshold'u arar."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="models_supervised")
    p.add_argument("--results_dir", type=str, default="results_supervised")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_data(df: pd.DataFrame, label_col: str, seed: int) -> tuple[pd.DataFrame, ...]:
    """Stratified 70/15/15 train/val/test ayrimi."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df[label_col], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[label_col], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def make_classifier(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(
            C=4.0,
            class_weight="balanced",
            max_iter=2000,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=350,
            l2_regularization=0.01,
            random_state=seed,
        )
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Bilinmeyen classifier: {name}")


def score_fn(model) -> Callable[[np.ndarray], np.ndarray]:
    if hasattr(model, "predict_proba"):
        return lambda X: model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return lambda X: model.decision_function(X)
    raise RuntimeError("Model score uretmiyor.")


def select_threshold(scores: np.ndarray, y: np.ndarray, metric: str) -> float:
    thresholds = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 999)))
    best_t = float(thresholds[0])
    best_value = -1.0

    for t in thresholds:
        pred = (scores >= t).astype(np.int64)
        precision = precision_score(y, pred, zero_division=0)
        recall = recall_score(y, pred, zero_division=0)
        f1 = f1_score(y, pred, zero_division=0)

        if metric == "f1":
            value = f1
        else:
            # 0.99 hedefinde iki metrikten biri dusuk kalmasin diye once
            # minimumu buyutur, esitlikte F1'i tercih eder.
            value = min(precision, recall) + 0.001 * f1

        if value > best_value:
            best_value = value
            best_t = float(t)

    return best_t


def evaluate(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/5] Veri yukleniyor: {args.data}")
    df = load_dataset(args.data, args.text_col, args.label_col)
    print(f"   Toplam: {len(df)}, dagilim: {df[args.label_col].value_counts().to_dict()}")
    train_df, val_df, test_df = split_data(df, args.label_col, args.seed)
    print(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    print(f"\n[2/5] DistilBERT yukleniyor: {args.bert_model}")
    bert_extractor = DistilBertFeatureExtractor(
        model_name=args.bert_model,
        max_length=args.max_length,
        device=args.device,
    )
    # DistilBERT uncased kendi icinde lower yapar. Stilometri icin case sinyalini
    # korumak daha faydali oldugundan burada lowercase kapali.
    preprocessor = EmailPreprocessor(lowercase=False)

    print("\n[3/5] Ozellik cikarimi ve fusion...")
    train_res, fusion, _ = run_full_pipeline(
        train_df,
        text_col=args.text_col,
        label_col=args.label_col,
        bert_extractor=bert_extractor,
        preprocessor=preprocessor,
        fit_fusion=True,
        bert_batch_size=args.bert_batch_size,
    )
    val_res, _, _ = run_full_pipeline(
        val_df,
        text_col=args.text_col,
        label_col=args.label_col,
        bert_extractor=bert_extractor,
        fusion=fusion,
        preprocessor=preprocessor,
        fit_fusion=False,
        bert_batch_size=args.bert_batch_size,
    )
    test_res, _, _ = run_full_pipeline(
        test_df,
        text_col=args.text_col,
        label_col=args.label_col,
        bert_extractor=bert_extractor,
        fusion=fusion,
        preprocessor=preprocessor,
        fit_fusion=False,
        bert_batch_size=args.bert_batch_size,
    )

    print(f"\n[4/5] Supervised classifier egitiliyor: {args.classifier}")
    clf = make_classifier(args.classifier, args.seed)
    clf.fit(train_res.X_fused, train_res.y)
    scorer = score_fn(clf)

    print("\n[5/5] Threshold kalibrasyonu ve degerlendirme...")
    val_scores = scorer(val_res.X_fused)
    test_scores = scorer(test_res.X_fused)
    threshold = select_threshold(val_scores, val_res.y, args.threshold_metric)
    val_metrics = evaluate(val_scores, val_res.y, threshold)
    test_metrics = evaluate(test_scores, test_res.y, threshold)

    print(f"\n=== Validasyon (threshold={threshold:.6f}) ===")
    for k, v in val_metrics.items():
        print(f"  {k}: {v}")
    print("\n=== Test ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    joblib.dump(clf, out_dir / "classifier.joblib")
    fusion.save(out_dir / "fusion.joblib")
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "bert_model": args.bert_model,
                "max_length": args.max_length,
                "classifier": args.classifier,
                "threshold_metric": args.threshold_metric,
                "threshold": threshold,
                "lowercase_preprocess": preprocessor.lowercase,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"validation": val_metrics, "test": test_metrics}, f, indent=2)

    print(f"\nClassifier: {out_dir / 'classifier.joblib'}")
    print(f"Fusion    : {out_dir / 'fusion.joblib'}")
    print(f"Metrikler : {res_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
