"""
Lightweight probe backends for frozen-embedding evaluation.

This module intentionally stays small:
- Linear probe via logistic regression
- MLP probe via a shallow PyTorch classifier
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class LinearProbeBackend:
    """Linear probe implemented with logistic regression."""

    def __init__(
        self,
        max_iter: int = 100,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ):
        # LogisticRegression uses C (inverse regularization strength).
        c_value = 1.0 / max(float(weight_decay), 1e-12)
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=int(max_iter),
                C=c_value,
                solver="lbfgs",
                random_state=int(random_state),
            ),
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "LinearProbeBackend":
        self.model.fit(x_train, y_train)
        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return self.model.predict(x_test)

    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(x_test)
        raise NotImplementedError("Current linear probe backend does not expose predict_proba")


class _MLPProbeNet(nn.Module):
    """Small MLP for frozen-embedding classification."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class _TrainValSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: Optional[np.ndarray]
    y_val: Optional[np.ndarray]


class MLPProbeBackend:
    """MLP probe trained only on extracted embeddings."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        patience: int = 10,
        random_state: int = 42,
        device: Optional[str] = None,
    ):
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.random_state = int(random_state)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = _MLPProbeNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            dropout=self.dropout,
        ).to(self.device)

    def _prepare_split(self, x: np.ndarray, y: np.ndarray) -> _TrainValSplit:
        if len(x) < 10:
            return _TrainValSplit(x_train=x, y_train=y, x_val=None, y_val=None)

        unique_classes, counts = np.unique(y, return_counts=True)
        can_stratify = np.all(counts >= 2)
        stratify = y if can_stratify else None

        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=0.1,
            random_state=self.random_state,
            stratify=stratify,
        )
        return _TrainValSplit(x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "MLPProbeBackend":
        x = np.asarray(x_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)

        if x.ndim != 2:
            raise ValueError(f"Expected 2D embeddings for MLP probe, got shape {x.shape}")
        if len(np.unique(y)) < 2:
            raise ValueError("MLP probe requires at least 2 classes in the training split")

        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        split = self._prepare_split(x, y)
        train_ds = TensorDataset(
            torch.from_numpy(split.x_train),
            torch.from_numpy(split.y_train),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=min(self.batch_size, len(train_ds)),
            shuffle=True,
            drop_last=False,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        best_state = copy.deepcopy(self.model.state_dict())
        best_val_loss = float("inf")
        epochs_without_improve = 0
        use_validation = split.x_val is not None and split.y_val is not None

        if use_validation:
            val_x = torch.from_numpy(split.x_val).to(self.device)
            val_y = torch.from_numpy(split.y_val).to(self.device)

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(batch_x)

            if not use_validation:
                continue

            self.model.eval()
            with torch.inference_mode():
                val_logits = self.model(val_x)
                val_loss = float(criterion(val_logits, val_y).item())

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self.patience:
                    logger.info(
                        "MLP probe early stopped at epoch %d with best val loss %.6f",
                        epoch + 1,
                        best_val_loss,
                    )
                    break

        if use_validation:
            self.model.load_state_dict(best_state)

        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(x_test)
        return np.argmax(probs, axis=1)

    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        x = np.asarray(x_test, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D embeddings for MLP probe, got shape {x.shape}")

        self.model.eval()
        with torch.inference_mode():
            x_tensor = torch.from_numpy(x).to(self.device)
            logits = self.model(x_tensor)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs
