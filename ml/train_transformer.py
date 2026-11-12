"""Train a PyTorch Temporal Transformer on shoulder-normalized continuous multi-sign ISL sentences."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from ml.features import normalize_sequence, save_feature_spec

DEFAULT_DATA_DIR = Path("ml/external_isl/Data")
DEFAULT_ARTIFACTS_DIR = Path("backend/artifacts")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "feature_spec.json"

SEQUENCE_LENGTH = 60
FEATURE_DIM = 258
TRANSITION_FRAMES = 4
SIGN_CLIP_FRAMES = 28  # 28 + 4 + 28 == 60

SENTENCE_DEFINITIONS: List[Tuple[str, Tuple[str, str]]] = [
    ("Hi, thank you!", ("HI", "THANKS")),
    ("Hi, I am cycling.", ("HI", "CYCLING")),
    ("Thank you for the fish.", ("THANKS", "FISH")),
    ("Hi, look at the plane.", ("HI", "PLANE")),
    ("I saw a cow while cycling.", ("CYCLING", "COW")),
    ("Hi, look at the fish.", ("HI", "FISH")),
    ("Thank you, have a safe flight.", ("THANKS", "PLANE")),
    ("There is a cow and a fish.", ("COW", "FISH")),
]


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for (batch, seq_len, d_model) tensors."""

    def __init__(self, d_model: int, max_len: int = SEQUENCE_LENGTH, dropout: float = 0.1) -> None:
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
        input_dim: int = FEATURE_DIM,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = len(SENTENCE_DEFINITIONS),
        max_len: int = SEQUENCE_LENGTH,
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


def _sort_numeric_key(path: Path) -> Tuple[int, str]:
    name = path.stem if path.is_file() else path.name
    return (0, f"{int(name):09d}") if name.isdigit() else (1, name)


def load_raw_sign_clips(data_dir: Path) -> Dict[str, List[np.ndarray]]:
    """Load all raw (20, 258) sign sequences grouped by sign class folder."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    clips_by_class: Dict[str, List[np.ndarray]] = {}
    for class_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
        seq_dirs = sorted([p for p in class_dir.iterdir() if p.is_dir()], key=_sort_numeric_key)
        class_clips: List[np.ndarray] = []
        for sdir in seq_dirs:
            frame_files = sorted(sdir.glob("*.npy"), key=_sort_numeric_key)
            if not frame_files:
                continue
            frames = [np.load(fp).astype(np.float32) for fp in frame_files]
            seq = np.stack(frames, axis=0)
            if seq.shape[1] != FEATURE_DIM:
                raise ValueError(f"Expected feature dim {FEATURE_DIM} in {sdir}, got {seq.shape}")
            class_clips.append(seq)
        clips_by_class[class_dir.name] = class_clips

    return clips_by_class


def split_raw_clips_zero_leakage(
    clips_by_class: Dict[str, List[np.ndarray]],
    train_count: int = 36,
    seed: int = 42,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
    """Split each class's 45 raw clips into 36 train clips and 9 untouched test clips."""
    rng = np.random.default_rng(seed)
    train_clips: Dict[str, List[np.ndarray]] = {}
    test_clips: Dict[str, List[np.ndarray]] = {}

    for cls_name, clips in clips_by_class.items():
        if len(clips) <= train_count:
            raise ValueError(f"Class {cls_name} has {len(clips)} clips; need > {train_count}.")
        perm = rng.permutation(len(clips))
        train_clips[cls_name] = [clips[i] for i in perm[:train_count]]
        test_clips[cls_name] = [clips[i] for i in perm[train_count:]]

    return train_clips, test_clips


def resample_clip(clip: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a (T, F) clip along time to (target_len, F)."""
    src_len, feat_dim = clip.shape
    if src_len == target_len:
        return clip.astype(np.float32, copy=False)
    src_x = np.arange(src_len, dtype=np.float32)
    dst_x = np.linspace(0.0, src_len - 1, num=target_len, dtype=np.float32)
    out = np.empty((target_len, feat_dim), dtype=np.float32)
    for col in range(feat_dim):
        out[:, col] = np.interp(dst_x, src_x, clip[:, col])
    return out


def chain_two_signs(
    clip_a: np.ndarray,
    clip_b: np.ndarray,
    len_a: int = SIGN_CLIP_FRAMES,
    transition_frames: int = TRANSITION_FRAMES,
    len_b: int = SIGN_CLIP_FRAMES,
) -> np.ndarray:
    """Chain two sign clips into (60, 258) with 4-frame linear transition interpolation."""
    part_a = resample_clip(clip_a, len_a)
    part_b = resample_clip(clip_b, len_b)

    start_vec = part_a[-1]
    end_vec = part_b[0]
    alphas = np.linspace(0.2, 0.8, num=transition_frames, dtype=np.float32)[:, None]
    transition = (1.0 - alphas) * start_vec[None, :] + alphas * end_vec[None, :]

    seq = np.concatenate([part_a, transition.astype(np.float32), part_b], axis=0)
    assert seq.shape == (SEQUENCE_LENGTH, FEATURE_DIM), f"Unexpected shape {seq.shape}"
    return seq


def _augment_normalized_for_webcam(norm_seq: np.ndarray, rng: np.random.Generator, noise_std: float) -> np.ndarray:
    """Apply cross-camera z-scale, visibility, and Gaussian jitter augmentation to normalized features."""
    out = norm_seq.copy()
    pose = out[:, :132].reshape(SEQUENCE_LENGTH, 33, 4)
    lh = out[:, 132:195].reshape(SEQUENCE_LENGTH, 21, 3)
    rh = out[:, 195:258].reshape(SEQUENCE_LENGTH, 21, 3)

    # Simulate depth/visibility variance between legacy mp.solutions.holistic and Tasks HolisticLandmarker
    z_scale = np.float32(rng.uniform(0.35, 1.25))
    pose[:, :25, 2] = np.clip(pose[:, :25, 2] * z_scale, -3.0, 3.0)
    vis_scale = np.float32(rng.uniform(0.75, 1.05))
    pose[:, :25, 3] = np.clip(pose[:, :25, 3] * vis_scale, 0.0, 1.0)

    lh_nz = np.abs(lh).sum(axis=(1, 2)) > 1e-6
    rh_nz = np.abs(rh).sum(axis=(1, 2)) > 1e-6
    lh[lh_nz, :, 2] = np.clip(lh[lh_nz, :, 2] * z_scale, -3.0, 3.0)
    rh[rh_nz, :, 2] = np.clip(rh[rh_nz, :, 2] * z_scale, -3.0, 3.0)

    out[:, :132] = pose.reshape(SEQUENCE_LENGTH, 132)
    out[:, 132:195] = lh.reshape(SEQUENCE_LENGTH, 63)
    out[:, 195:258] = rh.reshape(SEQUENCE_LENGTH, 63)

    noise = rng.normal(loc=0.0, scale=noise_std, size=out.shape).astype(np.float32)
    nonzero_mask = (np.abs(out) > 1e-8).astype(np.float32)
    return out + noise * nonzero_mask


def synthesize_sentence_dataset(
    clips_pool: Dict[str, List[np.ndarray]],
    per_sentence_count: int,
    rng: np.random.Generator,
    augment_noise: bool = False,
    noise_std: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Synthesize continuous multi-sign sequences across all 8 ISL sentences.
    Returns (raw_sequences, normalized_sequences, labels, names).
    """
    raw_list: List[np.ndarray] = []
    norm_list: List[np.ndarray] = []
    y_list: List[int] = []
    names: List[str] = []

    for label_idx, (sentence, (sign_a, sign_b)) in enumerate(SENTENCE_DEFINITIONS):
        pool_a = clips_pool[sign_a]
        pool_b = clips_pool[sign_b]
        slug = re.sub(r"[^a-z0-9]+", "_", sentence.lower()).strip("_")

        for item_idx in range(per_sentence_count):
            clip_a = pool_a[int(rng.integers(0, len(pool_a)))]
            clip_b = pool_b[int(rng.integers(0, len(pool_b)))]

            if augment_noise:
                len_a = int(rng.integers(20, 37))
                len_b = (SEQUENCE_LENGTH - TRANSITION_FRAMES) - len_a
                raw_seq = chain_two_signs(clip_a, clip_b, len_a=len_a, transition_frames=TRANSITION_FRAMES, len_b=len_b)
                norm_seq = _augment_normalized_for_webcam(normalize_sequence(raw_seq), rng=rng, noise_std=noise_std)
            else:
                raw_seq = chain_two_signs(clip_a, clip_b)
                norm_seq = normalize_sequence(raw_seq)

            raw_list.append(raw_seq.astype(np.float32))
            norm_list.append(norm_seq.astype(np.float32))
            y_list.append(label_idx)
            names.append(f"{slug}_{item_idx + 1:02d}")

    return (
        np.stack(raw_list, axis=0),
        np.stack(norm_list, axis=0),
        np.array(y_list, dtype=np.int64),
        names,
    )


def measure_inference_latency_ms(model: nn.Module, sample: torch.Tensor, runs: int = 100) -> float:
    """Measure mean single-sequence CPU inference latency in milliseconds."""
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            _ = model(sample)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(sample)
        elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_export(
    data_dir: Path,
    artifacts_dir: Path,
    spec_path: Path = DEFAULT_SPEC_PATH,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    rng = np.random.default_rng(seed)

    raw_clips = load_raw_sign_clips(data_dir)
    train_pool, test_pool = split_raw_clips_zero_leakage(raw_clips, train_count=36, seed=seed)

    _, X_train, y_train, _ = synthesize_sentence_dataset(
        train_pool, per_sentence_count=60, rng=rng, augment_noise=True, noise_std=0.02
    )
    X_test_raw, X_test_norm, y_test, test_names = synthesize_sentence_dataset(
        test_pool, per_sentence_count=15, rng=rng, augment_noise=False
    )

    labels = [s for s, _ in SENTENCE_DEFINITIONS]
    num_classes = len(labels)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    device = torch.device("cpu")
    model = ISLTransformer(
        input_dim=FEATURE_DIM,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        num_classes=num_classes,
        max_len=SEQUENCE_LENGTH,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(
        f"Synthesized & shoulder-normalized ISL dataset (T={SEQUENCE_LENGTH}, F={FEATURE_DIM}):\n"
        f"  Raw split per class: 36 train / 9 untouched test (zero leakage)\n"
        f"  Continuous train sequences: {len(X_train)} (60 x {num_classes} sentences)\n"
        f"  Continuous held-out test sequences: {len(X_test_norm)} (15 x {num_classes} sentences)"
    )

    final_train_loss = 0.0
    final_train_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * bx.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == by).sum().item()
            total += by.size(0)

        scheduler.step()
        final_train_loss = running_loss / max(total, 1)
        final_train_acc = correct / max(total, 1)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {final_train_loss:.4f} | Train Acc: {final_train_acc * 100:.2f}%"
            )

    model.eval()
    with torch.no_grad():
        test_tensor = torch.from_numpy(X_test_norm).to(device)
        test_logits = model(test_tensor)
        probs = torch.softmax(test_logits, dim=1).cpu().numpy()

    top1_preds = np.argmax(probs, axis=1)
    top1_acc = float(np.mean(top1_preds == y_test))

    top3_indices = np.argsort(probs, axis=1)[:, -min(3, num_classes):]
    top3_acc = float(np.mean([int(y_test[i] in top3_indices[i]) for i in range(len(y_test))]))

    cm = confusion_matrix(y_test, top1_preds, labels=list(range(num_classes)))
    per_sentence_acc: Dict[str, float] = {}
    for idx, label in enumerate(labels):
        row_total = int(cm[idx].sum())
        per_sentence_acc[label] = float(cm[idx, idx] / row_total) if row_total > 0 else 0.0

    single_sample = torch.from_numpy(X_test_norm[:1]).to(device)
    latency_ms = measure_inference_latency_ms(model, single_sample, runs=100)

    save_feature_spec(spec_path)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = artifacts_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale user calibration bank so retrained weights start clean
    cal_path = artifacts_dir / "user_calibration.npz"
    if cal_path.exists():
        cal_path.unlink()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "input_dim": FEATURE_DIM,
            "seq_len": SEQUENCE_LENGTH,
            "d_model": 128,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 256,
            "dropout": 0.1,
            "num_classes": num_classes,
            "normalization": "shoulder_midpoint_and_width",
        },
        "labels": labels,
    }
    torch.save(checkpoint, artifacts_dir / "isl_transformer.pt")
    torch.save(checkpoint, artifacts_dir / "isl_transformer_base.pt")

    # Save small normalized replay bank (5 clips per class = 40 clips) for balanced calibration
    replay_X_parts = []
    replay_y_parts = []
    for cls_id in range(num_classes):
        cls_mask = np.where(y_train == cls_id)[0][:5]
        replay_X_parts.append(X_train[cls_mask])
        replay_y_parts.append(y_train[cls_mask])
    np.savez_compressed(
        artifacts_dir / "replay_bank.npz",
        X=np.concatenate(replay_X_parts, axis=0),
        y=np.concatenate(replay_y_parts, axis=0),
    )

    labels_payload = {
        "labels": labels,
        "id_to_label": {str(i): lbl for i, lbl in enumerate(labels)},
        "label_to_id": {lbl: i for i, lbl in enumerate(labels)},
    }
    (artifacts_dir / "labels.json").write_text(
        json.dumps(labels_payload, indent=2), encoding="utf-8"
    )

    metrics_payload = {
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "per_sentence_accuracy": {k: round(v, 4) for k, v in per_sentence_acc.items()},
        "per_class_accuracy": {k: round(v, 4) for k, v in per_sentence_acc.items()},
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "inference_latency_ms": round(latency_ms, 3),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "normalization": "shoulder_midpoint_and_width",
        "num_train_sequences": int(len(X_train)),
        "num_test_sequences": int(len(X_test_norm)),
        "raw_train_clips_per_sign": 36,
        "raw_test_clips_per_sign": 9,
        "epochs": int(epochs),
        "final_train_loss": round(final_train_loss, 4),
        "final_train_accuracy": round(final_train_acc, 4),
    }
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    for old_sample in samples_dir.glob("*.npy"):
        old_sample.unlink()

    target_classes = [0, 1, 2, 4, 6]
    chosen_positions: List[int] = []
    for cls_id in target_classes:
        matches = np.where(y_test == cls_id)[0]
        if len(matches) > 0:
            chosen_positions.append(int(matches[0]))

    sample_manifest = []
    for out_i, pos in enumerate(chosen_positions[:5], start=1):
        true_label = labels[int(y_test[pos])]
        pred_label = labels[int(top1_preds[pos])]
        confidence = float(probs[pos, int(top1_preds[pos])])
        sample_filename = f"sample_{out_i}_{test_names[pos]}.npy"
        np.save(samples_dir / sample_filename, X_test_raw[pos].astype(np.float32))
        sample_manifest.append(
            {
                "file": sample_filename,
                "shape": list(X_test_raw[pos].shape),
                "true_label": true_label,
                "predicted_label": pred_label,
                "confidence": round(confidence, 4),
            }
        )

    (samples_dir / "manifest.json").write_text(
        json.dumps(sample_manifest, indent=2), encoding="utf-8"
    )

    print(f"\nHeld-out Continuous Sentence Test Evaluation ({len(X_test_norm)} sequences):")
    print(f"  Sentence Top-1 Accuracy: {top1_acc * 100:.2f}%")
    print(f"  Sentence Top-3 Accuracy: {top3_acc * 100:.2f}%")
    print(f"  Inference Latency: {latency_ms:.3f} ms/sequence")
    print(f"Exported artifacts to: {artifacts_dir}")

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ISL Continuous Multi-Sign Transformer.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--spec-path", type=Path, default=DEFAULT_SPEC_PATH)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_export(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        spec_path=args.spec_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
