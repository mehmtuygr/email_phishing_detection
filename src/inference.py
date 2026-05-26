"""Tek bir e-postayi egitilmis supervised classifier ile siniflandirir."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

from preprocessing import EmailPreprocessor
from stylometric_features import StylometricExtractor
from distilbert_features import DistilBertFeatureExtractor
from feature_fusion import FeatureFusion


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="classifier.joblib yolu")
    p.add_argument("--fusion", type=str, required=True, help="fusion.joblib yolu")
    p.add_argument("--config", type=str, required=True, help="config.json yolu")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Siniflandirilacak ham metin")
    src.add_argument("--file", type=str, help="Metin dosyasi yolu")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


class PhishingDetector:
    """DistilBERT + stilometri + supervised classifier inferans sarmalayicisi."""

    def __init__(
        self,
        model_path: str,
        fusion_path: str,
        config_path: str,
        device: str | None = None,
    ) -> None:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

        self.threshold = float(cfg["threshold"])
        self.classifier_name = cfg.get("classifier", "unknown")
        self.preprocessor = EmailPreprocessor(lowercase=cfg["lowercase_preprocess"])
        self.style_extractor = StylometricExtractor()
        self.bert_extractor = DistilBertFeatureExtractor(
            model_name=cfg["bert_model"],
            max_length=cfg["max_length"],
            device=device,
        )
        self.fusion = FeatureFusion.load(fusion_path)
        self.classifier = joblib.load(model_path)

    def _score(self, fused: np.ndarray) -> float:
        if hasattr(self.classifier, "predict_proba"):
            return float(self.classifier.predict_proba(fused)[0, 1])
        if hasattr(self.classifier, "decision_function"):
            return float(self.classifier.decision_function(fused)[0])
        raise RuntimeError("Classifier skor uretmiyor: predict_proba veya decision_function yok.")

    def predict(self, text: str) -> dict:
        t0 = time.perf_counter()

        clean, stats = self.preprocessor.clean(text)
        if clean is None:
            return {
                "label": "unknown",
                "score": float("nan"),
                "threshold": self.threshold,
                "reason": "Metin cok kisa ya da bos.",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        style_vec = self.style_extractor.extract(clean, stats).to_array()[None, :]
        bert_vec = self.bert_extractor.encode_one(clean)[None, :]
        fused = self.fusion.transform(bert_vec, style_vec)

        score = self._score(fused)
        is_phish = score >= self.threshold

        return {
            "label": "phishing" if is_phish else "legitimate",
            "score": score,
            "threshold": self.threshold,
            "classifier": self.classifier_name,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "stylometric_dims": int(style_vec.shape[1]),
            "bert_dims": int(bert_vec.shape[1]),
            "fused_dims": int(fused.shape[1]),
        }


def main() -> None:
    args = parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    else:
        text = args.text

    detector = PhishingDetector(
        model_path=args.model,
        fusion_path=args.fusion,
        config_path=args.config,
        device=args.device,
    )

    _ = detector.predict("warm up")
    result = detector.predict(text)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["label"] == "phishing":
        sys.exit(1)
    if result["label"] == "legitimate":
        sys.exit(0)
    sys.exit(2)


if __name__ == "__main__":
    main()
