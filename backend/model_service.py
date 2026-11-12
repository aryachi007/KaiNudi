"""PyTorch ISL Temporal Transformer loader, dynamic class expansion (model surgery), calibration, and reset."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from backend.config import DEFAULT_BASE_LABELS, settings
from ml.features import normalize_sequence


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding matching ml/train_transformer.py."""

    def __init__(self, d_model: int, max_len: int = 60, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class ISLTransformer(nn.Module):
    """Temporal Transformer Encoder classifier for (T=60, F=258) continuous ISL sequences."""

    def __init__(
        self,
        input_dim: int = 258,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 8,
        max_len: int = 60,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(self.input_proj(x))
        x = self.pos_encoder(x)
        x = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)


def _resample_sequence(arr: np.ndarray, target_len: int, feat_dim: int) -> np.ndarray:
    """Deterministically resample or zero-pad a (T, F) sequence to (target_len, feat_dim)."""
    if arr.ndim != 2 or arr.shape[1] != feat_dim:
        raise ValueError(f"Expected sequence shape (T, {feat_dim}), got {arr.shape}")
    num_frames = arr.shape[0]
    if num_frames == 0:
        return np.zeros((target_len, feat_dim), dtype=np.float32)
    if num_frames == target_len:
        return arr.astype(np.float32, copy=False)
    if num_frames == 1:
        out = np.zeros((target_len, feat_dim), dtype=np.float32)
        out[0] = arr[0]
        return out

    src_x = np.arange(num_frames, dtype=np.float32)
    dst_x = np.linspace(0.0, num_frames - 1, num=target_len, dtype=np.float32)
    out = np.empty((target_len, feat_dim), dtype=np.float32)
    for col in range(feat_dim):
        out[:, col] = np.interp(dst_x, src_x, arr[:, col])
    return out


class ISLModelService:
    """Manages loaded Transformer checkpoint, dynamic label expansion, calibration, and reset."""

    def __init__(self, artifacts_dir: Path | None = None, spec_path: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.spec_path = spec_path or settings.feature_spec_path
        self.feature_spec: Dict[str, Any] = {}
        self.labels: List[str] = list(DEFAULT_BASE_LABELS)
        self.base_labels: List[str] = list(DEFAULT_BASE_LABELS)
        self.config: Dict[str, Any] = {}
        self.model: Optional[ISLTransformer] = None
        self.seq_len: int = 60
        self.feat_dim: int = 258
        self.normalization: str = "shoulder_midpoint_and_width"
        self.user_calibration_samples: List[Tuple[np.ndarray, int]] = []
        self.load()

    def _save_labels_file(self, labels: List[str]) -> None:
        payload = {
            "labels": labels,
            "id_to_label": {str(i): lbl for i, lbl in enumerate(labels)},
            "label_to_id": {lbl: i for i, lbl in enumerate(labels)},
        }
        (self.artifacts_dir / "labels.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def load(self) -> None:
        if self.spec_path.exists():
            self.feature_spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
            self.seq_len = int(self.feature_spec.get("sequence_length", 60))
            self.feat_dim = int(self.feature_spec.get("feature_dim", 258))

        base_ckpt = self.artifacts_dir / "isl_transformer_base.pt"
        if base_ckpt.exists():
            base_data = torch.load(base_ckpt, map_location="cpu", weights_only=True)
            if "labels" in base_data:
                self.base_labels = list(base_data["labels"])

        labels_path = self.artifacts_dir / "labels.json"
        if labels_path.exists():
            labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
            loaded = list(labels_data.get("labels", []))
            if loaded:
                self.labels = loaded

        ckpt_path = self.artifacts_dir / "isl_transformer.pt"
        if ckpt_path.exists():
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg = dict(checkpoint["config"])
            self.config = cfg
            if "labels" in checkpoint and checkpoint["labels"]:
                self.labels = list(checkpoint["labels"])
            self.seq_len = int(cfg.get("seq_len", self.seq_len))
            self.feat_dim = int(cfg.get("input_dim", self.feat_dim))
            self.normalization = str(cfg.get("normalization", "shoulder_midpoint_and_width"))

            num_classes = int(cfg.get("num_classes", len(self.labels)))
            model = ISLTransformer(
                input_dim=self.feat_dim,
                d_model=int(cfg.get("d_model", 128)),
                nhead=int(cfg.get("nhead", 4)),
                num_layers=int(cfg.get("num_layers", 2)),
                dim_feedforward=int(cfg.get("dim_feedforward", 256)),
                dropout=float(cfg.get("dropout", 0.1)),
                num_classes=num_classes,
                max_len=self.seq_len,
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            self.model = model

        cal_bank = self.artifacts_dir / "user_calibration.npz"
        if cal_bank.exists():
            data = np.load(cal_bank)
            self.user_calibration_samples = [
                (data["X"][i].astype(np.float32), int(data["y"][i]))
                for i in range(len(data["y"]))
            ]
        else:
            self.user_calibration_samples = []

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.labels) > 0

    def get_labels_info(self) -> Dict[str, Any]:
        base_set = set(self.base_labels)
        return {
            "labels": list(self.labels),
            "num_classes": len(self.labels),
            "base_labels": list(self.base_labels),
            "custom_labels": [lbl for lbl in self.labels if lbl not in base_set],
        }

    def _preprocess(self, sequence: Any, force_mirror: bool = False) -> np.ndarray:
        arr = np.asarray(sequence, dtype=np.float32)
        arr = _resample_sequence(arr, target_len=self.seq_len, feat_dim=self.feat_dim)
        if self.normalization == "shoulder_midpoint_and_width":
            arr = normalize_sequence(arr, force_mirror=force_mirror)
        return arr

    def _expand_classifier_head(self, new_label: str) -> int:
        """Perform PyTorch model surgery to add a new output neuron while preserving old weights."""
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        old_head = self.model.classifier
        hidden_dim = old_head.in_features
        old_classes = old_head.out_features
        new_classes = old_classes + 1

        new_head = nn.Linear(hidden_dim, new_classes)
        with torch.no_grad():
            new_head.weight[:old_classes].copy_(old_head.weight)
            new_head.bias[:old_classes].copy_(old_head.bias)
            # Match existing weight scale for the newly initialized neuron
            weight_std = float(old_head.weight.std().item()) or 0.02
            nn.init.normal_(new_head.weight[old_classes], mean=0.0, std=weight_std)
            new_head.bias[old_classes].zero_()

        self.model.classifier = new_head
        self.labels.append(new_label)
        self.config["num_classes"] = new_classes
        self._save_labels_file(self.labels)
        return old_classes

    def classify_sequence(self, sequence: Any, force_mirror: bool = False) -> Dict[str, Any]:
        """Classify a (T, 258) landmark sequence into recognized_text, confidence, and top3."""
        if not self.is_ready or self.model is None:
            self.load()
        if not self.is_ready or self.model is None:
            raise RuntimeError("ISL Transformer artifacts are not loaded. Run ml/train_transformer.py first.")

        arr = self._preprocess(sequence, force_mirror=force_mirror)
        tensor = torch.from_numpy(arr).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        sorted_indices = np.argsort(probs)[::-1]
        top_idx = int(sorted_indices[0])
        top3 = [
            {
                "label": self.labels[int(idx)],
                "confidence": round(float(probs[int(idx)]), 4),
            }
            for idx in sorted_indices[: min(3, len(self.labels))]
        ]

        return {
            "recognized_text": self.labels[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "top3": top3,
        }

    def reset_model(self) -> Dict[str, Any]:
        """Restore the clean multi-class base checkpoint, reset labels.json, and clear user calibration."""
        base_ckpt = self.artifacts_dir / "isl_transformer_base.pt"
        active_ckpt = self.artifacts_dir / "isl_transformer.pt"
        if not base_ckpt.exists():
            raise FileNotFoundError(
                "Base checkpoint backend/artifacts/isl_transformer_base.pt not found. Run ml/train_transformer.py."
            )

        shutil.copy2(base_ckpt, active_ckpt)
        base_data = torch.load(base_ckpt, map_location="cpu", weights_only=True)
        restored_labels = list(base_data.get("labels", DEFAULT_BASE_LABELS))
        self._save_labels_file(restored_labels)

        cal_bank = self.artifacts_dir / "user_calibration.npz"
        if cal_bank.exists():
            cal_bank.unlink()
        self.user_calibration_samples = []
        self.load()
        return {
            "status": "reset",
            "message": "Restored clean base 8-class weights and cleared custom classes.",
            "num_classes": len(self.labels),
            "labels": list(self.labels),
        }

    def calibrate_sequence(
        self,
        sequence: Any,
        label: str,
        epochs: int = 15,
        force_mirror: bool = False,
    ) -> Dict[str, Any]:
        """
        Teach a new ISL sentence (via PyTorch classifier surgery) or refine an existing one,
        fine-tuning on a class-balanced replay + user calibration dataset.
        """
        if not self.is_ready or self.model is None:
            self.load()
        if not self.is_ready or self.model is None:
            raise RuntimeError("ISL Transformer artifacts are not loaded.")

        cleaned_label = (label or "").strip()
        if not cleaned_label:
            raise ValueError("Calibration label cannot be empty.")

        t0 = time.perf_counter()

        # Match existing label (case-insensitive) or dynamically expand the classifier head
        is_new_class = False
        existing_idx = next(
            (i for i, lbl in enumerate(self.labels) if lbl.strip().lower() == cleaned_label.lower()),
            None,
        )
        if existing_idx is not None:
            target_id = existing_idx
            cleaned_label = self.labels[existing_idx]
        else:
            target_id = self._expand_classifier_head(cleaned_label)
            is_new_class = True

        norm_seq = self._preprocess(sequence, force_mirror=force_mirror)
        self.user_calibration_samples.append((norm_seq, target_id))
        if len(self.user_calibration_samples) > 80:
            self.user_calibration_samples = self.user_calibration_samples[-80:]

        np.savez_compressed(
            self.artifacts_dir / "user_calibration.npz",
            X=np.stack([s[0] for s in self.user_calibration_samples], axis=0),
            y=np.array([s[1] for s in self.user_calibration_samples], dtype=np.int64),
        )

        # Build class-balanced training set across all current classes (base + custom)
        rng = np.random.default_rng(int(time.time() * 1000) % (2**31 - 1))
        per_class_pool: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(self.labels))}

        replay_path = self.artifacts_dir / "replay_bank.npz"
        replay_X = None
        replay_y = None
        if replay_path.exists():
            replay = np.load(replay_path)
            replay_X = replay["X"].astype(np.float32)
            replay_y = replay["y"].astype(np.int64)
            for rx, ry in zip(replay_X, replay_y):
                if int(ry) in per_class_pool:
                    per_class_pool[int(ry)].append(rx)

        for ux, uy in self.user_calibration_samples:
            if uy in per_class_pool:
                per_class_pool[uy].append(ux)

        target_per_class = 8
        X_parts: List[np.ndarray] = []
        y_parts: List[int] = []
        for cls_id, pool in per_class_pool.items():
            if not pool:
                continue
            for k in range(target_per_class):
                base_clip = pool[k % len(pool)]
                noise = rng.normal(0.0, 0.01, size=base_clip.shape).astype(np.float32)
                mask = (np.abs(base_clip) > 1e-8).astype(np.float32)
                X_parts.append(base_clip + noise * mask)
                y_parts.append(cls_id)

        X_cal = np.stack(X_parts, axis=0)
        y_cal = np.array(y_parts, dtype=np.int64)

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

        lr = 8e-3 if is_new_class else 3e-3
        optimizer = torch.optim.AdamW(self.model.classifier.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        bx = torch.from_numpy(X_cal)
        by = torch.from_numpy(y_cal)

        self.model.train()
        final_loss = 0.0
        for _ in range(max(1, min(epochs, 30))):
            perm = torch.randperm(len(bx))
            optimizer.zero_grad()
            logits = self.model(bx[perm])
            loss = criterion(logits, by[perm])
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        for param in self.model.parameters():
            param.requires_grad = True
        self.model.eval()

        replay_acc = 1.0
        if replay_X is not None and replay_y is not None:
            with torch.no_grad():
                rep_preds = self.model(torch.from_numpy(replay_X)).argmax(dim=1).numpy()
                replay_acc = float(np.mean(rep_preds == replay_y))

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config or {
                "input_dim": self.feat_dim,
                "seq_len": self.seq_len,
                "d_model": 128,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 256,
                "dropout": 0.1,
                "num_classes": len(self.labels),
                "normalization": self.normalization,
            },
            "labels": list(self.labels),
        }
        torch.save(checkpoint, self.artifacts_dir / "isl_transformer.pt")
        self._save_labels_file(self.labels)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        post_pred = self.classify_sequence(sequence, force_mirror=force_mirror)
        calibrated_classes = sorted({self.labels[c] for _, c in self.user_calibration_samples if c < len(self.labels)})

        return {
            "status": "calibrated",
            "label": cleaned_label,
            "is_new_class": is_new_class,
            "num_classes": len(self.labels),
            "labels": list(self.labels),
            "epochs": epochs,
            "calibration_samples": len(self.user_calibration_samples),
            "calibrated_classes": calibrated_classes,
            "replay_accuracy": round(replay_acc, 4),
            "final_loss": round(final_loss, 4),
            "elapsed_ms": elapsed_ms,
            "post_calibration_prediction": post_pred,
        }

    def get_metrics(self) -> Dict[str, Any]:
        metrics_path = self.artifacts_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Metrics file not found at {metrics_path}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def list_sample_sequences(self, include_data: bool = False) -> List[Dict[str, Any]]:
        samples_dir = self.artifacts_dir / "samples"
        manifest_path = samples_dir / "manifest.json"
        items: List[Dict[str, Any]] = []

        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for idx, entry in enumerate(manifest, start=1):
                fname = entry["file"]
                fpath = samples_dir / fname
                record: Dict[str, Any] = {
                    "id": idx,
                    "filename": fname,
                    "true_label": entry.get("true_label"),
                    "predicted_label": entry.get("predicted_label"),
                    "confidence": entry.get("confidence"),
                    "shape": entry.get("shape", [self.seq_len, self.feat_dim]),
                }
                if include_data and fpath.exists():
                    record["sequence"] = np.load(fpath).astype(np.float32).tolist()
                items.append(record)
            return items

        if samples_dir.exists():
            for idx, fpath in enumerate(sorted(samples_dir.glob("*.npy")), start=1):
                arr = np.load(fpath).astype(np.float32)
                record = {
                    "id": idx,
                    "filename": fpath.name,
                    "shape": list(arr.shape),
                }
                if include_data:
                    record["sequence"] = arr.tolist()
                items.append(record)
        return items

    def load_sample_sequence(self, filename: str) -> np.ndarray:
        samples_dir = (self.artifacts_dir / "samples").resolve()
        target = (samples_dir / filename).resolve()
        if target.parent != samples_dir or not target.exists() or target.suffix != ".npy":
            raise FileNotFoundError(f"Sample sequence not found: {filename}")
        return np.load(target).astype(np.float32)


model_service = ISLModelService()
