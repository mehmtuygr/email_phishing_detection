"""DistilBERT ve stilometrik özellikleri z-score normalize edip birleştirir."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


@dataclass
class FusionConfig:
    distilbert_dim: int
    stylometric_dim: int

    @property
    def total_dim(self) -> int:
        return self.distilbert_dim + self.stylometric_dim


class FeatureFusion:
    def __init__(self) -> None:
        self.bert_scaler: Optional[StandardScaler] = None
        self.style_scaler: Optional[StandardScaler] = None
        self.config: Optional[FusionConfig] = None

    def fit(self, X_bert: np.ndarray, X_style: np.ndarray) -> "FeatureFusion":
        self._check_shapes(X_bert, X_style)
        self.bert_scaler = StandardScaler().fit(X_bert)
        self.style_scaler = StandardScaler().fit(X_style)
        self.config = FusionConfig(
            distilbert_dim=X_bert.shape[1],
            stylometric_dim=X_style.shape[1],
        )
        return self

    def transform(self, X_bert: np.ndarray, X_style: np.ndarray) -> np.ndarray:
        if self.bert_scaler is None or self.style_scaler is None:
            raise RuntimeError("FeatureFusion önce fit edilmelidir.")
        self._check_shapes(X_bert, X_style)
        return np.concatenate(
            [self.bert_scaler.transform(X_bert), self.style_scaler.transform(X_style)],
            axis=1,
        ).astype(np.float32)

    def fit_transform(self, X_bert: np.ndarray, X_style: np.ndarray) -> np.ndarray:
        return self.fit(X_bert, X_style).transform(X_bert, X_style)

    def save(self, path: str | Path) -> None:
        if self.config is None:
            raise RuntimeError("Kaydetmeden önce fit ediniz.")
        joblib.dump(
            {"bert_scaler": self.bert_scaler, "style_scaler": self.style_scaler, "config": self.config},
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureFusion":
        data = joblib.load(path)
        obj = cls()
        obj.bert_scaler = data["bert_scaler"]
        obj.style_scaler = data["style_scaler"]
        obj.config = data["config"]
        return obj

    @staticmethod
    def _check_shapes(X_bert: np.ndarray, X_style: np.ndarray) -> None:
        if X_bert.ndim != 2 or X_style.ndim != 2:
            raise ValueError("Her iki giriş de 2B (N, D) olmalıdır.")
        if X_bert.shape[0] != X_style.shape[0]:
            raise ValueError(
                f"Örnek sayıları uyuşmuyor: {X_bert.shape[0]} vs {X_style.shape[0]}"
            )
