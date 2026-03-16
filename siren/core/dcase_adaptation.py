"""
DCASE auxiliary adaptation utilities.

This module implements a lightweight frozen-feature adaptation stage:
- Projection: Linear(input_dim, adaptation_dim)
- Classifier: Linear(adaptation_dim, num_classes)

The trained projection is then used to transform features for ASD.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def collect_merged_year_train_files(data_loader) -> List[str]:
    """
    Collect merged train files from both development/*/train and evaluation/*/train.
    """
    files: List[str] = []

    for machine_type in data_loader.get_machine_types():
        files.extend(data_loader.get_dev_train_files(machine_type))

    for machine_type in data_loader.get_eval_machine_types():
        files.extend(data_loader.get_eval_train_files(machine_type))

    return sorted(set(files))


def _parse_machine_type_from_path(file_path: str) -> str:
    p = Path(file_path)
    parts = list(p.parts)
    if "train" in parts:
        idx = max(i for i, token in enumerate(parts) if token == "train")
        if idx > 0:
            return parts[idx - 1]
    if len(parts) >= 3:
        return parts[-3]
    return "unknown_machine"


def build_aux_label_from_file(file_path: str, year: int) -> str:
    """
    Build filename-derived classification label for DCASE adaptation.
    """
    stem = Path(file_path).stem

    if year == 2020:
        machine_type = _parse_machine_type_from_path(file_path)
        match = re.search(r"normal_(id_\d+)_", stem)
        if not match:
            raise ValueError(f"Cannot parse DCASE2020 machine_id from: {file_path}")
        machine_id = match.group(1)
        return f"{machine_type}_{machine_id}"

    if year in [2021, 2022, 2023, 2024, 2025]:
        tokens = stem.split("_")
        if len(tokens) <= 5:
            raise ValueError(
                f"Expected at least 6 tokens for DCASE{year} label parsing, got {len(tokens)}: {file_path}"
            )
        tokens = tokens[:5] + tokens[6:]
        return "_".join(tokens)

    raise ValueError(f"Unsupported DCASE year for adaptation: {year}")


def build_year_label_mapping(files: List[str], year: int) -> Tuple[List[str], Dict[str, int], List[int]]:
    """
    Build labels and global label->id mapping for a year-level merged train set.
    """
    labels = [build_aux_label_from_file(fp, year) for fp in files]
    uniq_labels = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(uniq_labels)}
    label_ids = [label_to_id[label] for label in labels]
    return labels, label_to_id, label_ids


def standardize_extractor_features(features: List[torch.Tensor]) -> torch.Tensor:
    """
    Convert extractor outputs into sample-level 1D embeddings [N, D].
    """
    vectors: List[torch.Tensor] = []
    for feat in features:
        t = feat if isinstance(feat, torch.Tensor) else torch.tensor(feat)
        if t.dim() == 2:
            t = t.mean(dim=0)
        elif t.dim() != 1:
            raise ValueError(f"Unsupported feature shape for adaptation: {tuple(t.shape)}")
        vectors.append(t.float())
    return torch.stack(vectors, dim=0)


class _LinearAdaptationModel(nn.Module):
    def __init__(self, input_dim: int, adaptation_dim: int, num_classes: int):
        super().__init__()
        self.projection = nn.Linear(input_dim, adaptation_dim)
        self.classifier = nn.Linear(adaptation_dim, num_classes)

    def forward(self, x: torch.Tensor):
        z = self.projection(x)
        logits = self.classifier(z)
        return z, logits


class DCASELinearFeatureAdapter:
    """
    Lightweight adaptation model for frozen extractor features.
    """

    def __init__(
        self,
        year: int,
        input_dim: int,
        adaptation_dim: int,
        label_to_id: Dict[str, int],
        device: str = "cpu",
    ):
        self.year = int(year)
        self.input_dim = int(input_dim)
        self.adaptation_dim = int(adaptation_dim)
        self.label_to_id = dict(label_to_id)
        self.num_classes = len(self.label_to_id)
        self.device = device
        self.model = _LinearAdaptationModel(
            input_dim=self.input_dim,
            adaptation_dim=self.adaptation_dim,
            num_classes=self.num_classes,
        ).to(self.device)
        self.training_history: Dict[str, List[float]] = {"epoch_loss": []}

    def fit(
        self,
        features: torch.Tensor,
        label_ids: List[int],
        epochs: int = 10,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
    ) -> Dict:
        self.model.train()

        x = features.float()
        y = torch.tensor(label_ids, dtype=torch.long)

        ds = TensorDataset(x, y)
        loader = DataLoader(
            ds,
            batch_size=max(1, min(int(batch_size), len(ds))),
            shuffle=True,
            drop_last=False,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(lr),
            weight_decay=float(weight_decay),
        )

        for epoch in range(int(epochs)):
            running_loss = 0.0
            num_samples = 0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                _, logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                bsz = xb.size(0)
                running_loss += float(loss.item()) * bsz
                num_samples += bsz

            epoch_loss = running_loss / max(1, num_samples)
            self.training_history["epoch_loss"].append(epoch_loss)
            logger.info(
                "DCASE adaptation year=%s epoch=%d/%d loss=%.6f",
                self.year,
                epoch + 1,
                int(epochs),
                epoch_loss,
            )

        return {
            "final_loss": self.training_history["epoch_loss"][-1] if self.training_history["epoch_loss"] else None,
            "epochs": int(epochs),
            "num_samples": int(len(ds)),
            "input_dim": self.input_dim,
            "adaptation_dim": self.adaptation_dim,
            "num_classes": self.num_classes,
        }

    def transform_tensor(self, features: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.inference_mode():
            projected = self.model.projection(features.to(self.device))
        return projected.detach().cpu()

    def save(self, checkpoint_path: str) -> None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        payload = {
            "year": self.year,
            "input_dim": self.input_dim,
            "adaptation_dim": self.adaptation_dim,
            "label_to_id": self.label_to_id,
            "state_dict": self.model.state_dict(),
            "training_history": self.training_history,
        }
        torch.save(payload, checkpoint_path)

    @classmethod
    def load(cls, checkpoint_path: str, device: str = "cpu") -> "DCASELinearFeatureAdapter":
        payload = torch.load(checkpoint_path, map_location=device)
        adapter = cls(
            year=payload["year"],
            input_dim=payload["input_dim"],
            adaptation_dim=payload["adaptation_dim"],
            label_to_id=payload["label_to_id"],
            device=device,
        )
        adapter.model.load_state_dict(payload["state_dict"])
        adapter.training_history = payload.get("training_history", {"epoch_loss": []})
        return adapter

    def to_summary(self) -> Dict:
        return {
            "year": self.year,
            "input_dim": self.input_dim,
            "adaptation_dim": self.adaptation_dim,
            "num_classes": self.num_classes,
            "label_count": len(self.label_to_id),
            "final_loss": self.training_history["epoch_loss"][-1] if self.training_history["epoch_loss"] else None,
        }


def save_adaptation_artifacts(
    adapter: DCASELinearFeatureAdapter,
    label_to_id: Dict[str, int],
    train_files: List[str],
    train_labels: List[str],
    artifact_dir: str,
    year: int,
    train_info: Dict,
) -> Dict[str, str]:
    """
    Save adaptation artifacts (checkpoint, label map, summary) to artifact_dir.
    """
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / f"dcase{year}_adapter.pt"
    label_map_path = out_dir / f"dcase{year}_label_to_id.json"
    summary_path = out_dir / f"dcase{year}_adaptation_summary.json"

    adapter.save(str(checkpoint_path))

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_to_id, f, indent=2, ensure_ascii=False)

    summary = {
        "year": int(year),
        "adapter": adapter.to_summary(),
        "train_info": train_info,
        "num_train_files": len(train_files),
        "checkpoint_path": str(checkpoint_path),
        "label_map_path": str(label_map_path),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "checkpoint_path": str(checkpoint_path),
        "label_map_path": str(label_map_path),
        "summary_path": str(summary_path),
    }
