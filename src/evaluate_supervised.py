"""Kaydedilmis supervised classifier modelini etiketli CSV uzerinde degerlendirir."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from preprocessing import EmailPreprocessor
from distilbert_features import DistilBertFeatureExtractor
from feature_fusion import FeatureFusion
from pipeline import load_dataset, run_full_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="classifier.joblib yolu")
    p.add_argument("--fusion", type=str, required=True, help="fusion.joblib yolu")
    p.add_argument("--config", type=str, required=True, help="config.json yolu")
    p.add_argument("--data", type=str, required=True, help="Etiketli CSV yolu")
    p.add_argument("--text_col", type=str, default="text")
    p.add_argument("--label_col", type=str, default="label")
    p.add_argument("--bert_batch_size", type=int, default=32)
    p.add_argument("--out_dir", type=str, default="results_supervised_eval")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def score_classifier(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    raise RuntimeError("Classifier skor uretmiyor: predict_proba veya decision_function yok.")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    bert_extractor = DistilBertFeatureExtractor(
        model_name=cfg["bert_model"],
        max_length=cfg["max_length"],
        device=args.device,
    )
    preprocessor = EmailPreprocessor(lowercase=cfg["lowercase_preprocess"])
    fusion = FeatureFusion.load(args.fusion)
    classifier = joblib.load(args.model)
    threshold = float(cfg["threshold"])

    df = load_dataset(args.data, args.text_col, args.label_col)
    res, _, _ = run_full_pipeline(
        df,
        text_col=args.text_col,
        label_col=args.label_col,
        bert_extractor=bert_extractor,
        fusion=fusion,
        fit_fusion=False,
        preprocessor=preprocessor,
        bert_batch_size=args.bert_batch_size,
    )
    if res.y is None:
        raise ValueError("Veri setinde etiket sutunu bulunamadi; degerlendirme yapilamaz.")

    scores = score_classifier(classifier, res.X_fused)
    pred = (scores >= threshold).astype(np.int64)

    metrics = {
        "accuracy": float(accuracy_score(res.y, pred)),
        "precision": float(precision_score(res.y, pred, zero_division=0)),
        "recall": float(recall_score(res.y, pred, zero_division=0)),
        "f1": float(f1_score(res.y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(res.y, scores)),
        "average_precision": float(average_precision_score(res.y, scores)),
        "threshold": threshold,
        "n_samples": int(len(res.y)),
        "confusion_matrix": confusion_matrix(res.y, pred).tolist(),
    }

    print("=== Supervised Degerlendirme Sonuclari ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    with open(out_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nMetrikler: {out_dir / 'eval_metrics.json'}")


if __name__ == "__main__":
    main()
