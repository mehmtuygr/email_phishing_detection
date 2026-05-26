"""DistilBERT [CLS] gömme vektörleri çıkarır (768 boyut, frozen)."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


DEFAULT_MODEL = "distilbert-base-uncased"


class _TextDataset(Dataset):
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


class DistilBertFeatureExtractor:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_length: int = 256,
        pooling: str = "cls",
        device: str | None = None,
    ) -> None:
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be 'cls' or 'mean'")

        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        except Exception as e:
            raise RuntimeError(
                "DistilBERT yerel cache'ten yuklenemedi. Internet yoksa modeli bir kez "
                "indirmeniz veya --bert_model ile yerel model klasoru vermeniz gerekir. "
                f"Model: {model_name}. Orijinal hata: {e}"
            ) from e
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.embedding_dim: int = self.model.config.hidden_size

    @torch.inference_mode()
    def encode(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        texts_list = list(texts)
        if not texts_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        loader = DataLoader(
            _TextDataset(texts_list),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: batch,
        )

        all_embeddings: list[np.ndarray] = []
        for batch in tqdm(loader, desc="DistilBERT encoding", disable=not show_progress):
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            last_hidden = self.model(**enc).last_hidden_state

            if self.pooling == "cls":
                pooled = last_hidden[:, 0, :]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            all_embeddings.append(pooled.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    @torch.inference_mode()
    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text], batch_size=1, show_progress=False)[0]
