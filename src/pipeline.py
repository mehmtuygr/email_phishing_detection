"""Ön işleme, özellik çıkarımı ve füzyon adımlarını koordine eder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from preprocessing import EmailPreprocessor, CleaningStats
from stylometric_features import StylometricExtractor, StylometricFeatures
from distilbert_features import DistilBertFeatureExtractor
from feature_fusion import FeatureFusion


@dataclass
class ExtractionResult:
    X_fused: np.ndarray
    X_bert: np.ndarray
    X_style: np.ndarray
    y: Optional[np.ndarray]
    kept_indices: np.ndarray


def load_dataset(
    csv_path: str | Path,
    text_col: str = "text",
    label_col: str = "label",
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if text_col not in df.columns:
        raise ValueError(f"CSV'de '{text_col}' sütunu yok. Sütunlar: {list(df.columns)}")
    df = df.dropna(subset=[text_col]).reset_index(drop=True)
    df[text_col] = df[text_col].astype(str)
    if label_col in df.columns:
        df[label_col] = df[label_col].astype(int)
    return df


def extract_features(
    texts: list[str],
    bert_extractor: DistilBertFeatureExtractor,
    style_extractor: StylometricExtractor,
    preprocessor: EmailPreprocessor,
    bert_batch_size: int = 32,
    show_progress: bool = True,
    labels: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    cleaned: list[str] = []
    style_vecs: list[np.ndarray] = []
    kept: list[int] = []

    iterator = enumerate(texts)
    if show_progress:
        iterator = tqdm(list(iterator), desc="Ön işleme + stilometri")

    for i, raw in iterator:
        c, stats = preprocessor.clean(raw)
        if c is None:
            continue
        cleaned.append(c)
        style_vecs.append(style_extractor.extract(c, stats).to_array())
        kept.append(i)

    if not cleaned:
        empty_bert = np.zeros((0, bert_extractor.embedding_dim), dtype=np.float32)
        empty_style = np.zeros((0, len(StylometricFeatures.feature_names())), dtype=np.float32)
        return empty_bert, empty_style, np.array(kept, dtype=np.int64), None

    X_style = np.stack(style_vecs, axis=0).astype(np.float32)
    X_bert = bert_extractor.encode(cleaned, batch_size=bert_batch_size, show_progress=show_progress)

    kept_arr = np.array(kept, dtype=np.int64)
    y_kept = labels[kept_arr] if labels is not None else None
    return X_bert, X_style, kept_arr, y_kept


def run_full_pipeline(
    df: pd.DataFrame,
    *,
    text_col: str = "text",
    label_col: str = "label",
    bert_extractor: Optional[DistilBertFeatureExtractor] = None,
    fusion: Optional[FeatureFusion] = None,
    fit_fusion: bool = False,
    preprocessor: Optional[EmailPreprocessor] = None,
    bert_batch_size: int = 32,
    show_progress: bool = True,
) -> tuple[ExtractionResult, FeatureFusion, DistilBertFeatureExtractor]:
    if preprocessor is None:
        preprocessor = EmailPreprocessor(lowercase=True)
    if bert_extractor is None:
        bert_extractor = DistilBertFeatureExtractor()
    style_extractor = StylometricExtractor()

    texts = df[text_col].tolist()
    labels = df[label_col].to_numpy() if label_col in df.columns else None

    X_bert, X_style, kept_idx, y_kept = extract_features(
        texts=texts,
        bert_extractor=bert_extractor,
        style_extractor=style_extractor,
        preprocessor=preprocessor,
        bert_batch_size=bert_batch_size,
        show_progress=show_progress,
        labels=labels,
    )

    if fusion is None:
        fusion = FeatureFusion()
        fit_fusion = True

    X_fused = fusion.fit_transform(X_bert, X_style) if fit_fusion else fusion.transform(X_bert, X_style)

    return (
        ExtractionResult(
            X_fused=X_fused,
            X_bert=X_bert,
            X_style=X_style,
            y=y_kept,
            kept_indices=kept_idx,
        ),
        fusion,
        bert_extractor,
    )
