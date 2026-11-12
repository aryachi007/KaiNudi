"""Deterministic 258-float holistic feature extraction, orientation alignment, and normalization (T=60, F=258)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision.holistic_landmarker import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
)

HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "holistic_landmarker.task"
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "feature_spec.json"

SEQUENCE_LENGTH = 60
FEATURE_DIM = 258
POSE_LANDMARK_COUNT = 33
HAND_LANDMARK_COUNT = 21

POSE_INDICES: List[int] = list(range(POSE_LANDMARK_COUNT))
LEFT_HAND_INDICES: List[int] = list(range(HAND_LANDMARK_COUNT))
RIGHT_HAND_INDICES: List[int] = list(range(HAND_LANDMARK_COUNT))

# MediaPipe Pose symmetric left/right landmark index pairs
POSE_LR_SWAP_PAIRS: List[Tuple[int, int]] = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

SENTENCE_SIGN_CHAINS: List[Dict[str, Any]] = [
    {"sentence": "Hi, thank you!", "signs": ["HI", "THANKS"]},
    {"sentence": "Hi, I am cycling.", "signs": ["HI", "CYCLING"]},
    {"sentence": "Thank you for the fish.", "signs": ["THANKS", "FISH"]},
    {"sentence": "Hi, look at the plane.", "signs": ["HI", "PLANE"]},
    {"sentence": "I saw a cow while cycling.", "signs": ["CYCLING", "COW"]},
    {"sentence": "Hi, look at the fish.", "signs": ["HI", "FISH"]},
    {"sentence": "Thank you, have a safe flight.", "signs": ["THANKS", "PLANE"]},
    {"sentence": "There is a cow and a fish.", "signs": ["COW", "FISH"]},
]
CLASSES: List[str] = [item["sentence"] for item in SENTENCE_SIGN_CHAINS]

assert (POSE_LANDMARK_COUNT * 4) + (HAND_LANDMARK_COUNT * 3) + (HAND_LANDMARK_COUNT * 3) == FEATURE_DIM


def align_sequence_orientation(seq: np.ndarray, force_mirror: bool = False) -> np.ndarray:
    """
    Ensure live webcam orientation matches ml/external_isl/Data (where pose[11].x > pose[12].x).

    If force_mirror=True or shoulders are horizontally inverted (mean(pose[11].x) < mean(pose[12].x),
    as happens with hardware-mirrored cameras), flip x -> 1.0 - x, swap symmetric pose L/R pairs,
    and swap left_hand [132..195] <-> right_hand [195..258].
    """
    arr = np.asarray(seq, dtype=np.float32)
    t_steps = arr.shape[0]
    pose = arr[:, :132].reshape(t_steps, POSE_LANDMARK_COUNT, 4)

    valid = (np.abs(pose[:, 11, :2]).sum(axis=1) > 1e-6) & (np.abs(pose[:, 12, :2]).sum(axis=1) > 1e-6)
    auto_inverted = bool(np.any(valid) and float(pose[valid, 11, 0].mean()) < float(pose[valid, 12, 0].mean()))

    if not force_mirror and not auto_inverted:
        return arr

    out = arr.copy()
    p = out[:, :132].reshape(t_steps, POSE_LANDMARK_COUNT, 4)
    lh = out[:, 132:195].reshape(t_steps, HAND_LANDMARK_COUNT, 3)
    rh = out[:, 195:258].reshape(t_steps, HAND_LANDMARK_COUNT, 3)

    # Flip x on non-zero pose/hand landmarks
    pose_nz = np.abs(p[:, :, :3]).sum(axis=2) > 1e-6
    p[pose_nz, 0] = 1.0 - p[pose_nz, 0]
    for a, b in POSE_LR_SWAP_PAIRS:
        tmp = p[:, a, :].copy()
        p[:, a, :] = p[:, b, :]
        p[:, b, :] = tmp

    lh_nz = np.abs(lh).sum(axis=(1, 2)) > 1e-6
    rh_nz = np.abs(rh).sum(axis=(1, 2)) > 1e-6
    lh[lh_nz, :, 0] = 1.0 - lh[lh_nz, :, 0]
    rh[rh_nz, :, 0] = 1.0 - rh[rh_nz, :, 0]

    # Swap left_hand <-> right_hand blocks
    out[:, :132] = p.reshape(t_steps, 132)
    out[:, 132:195] = rh.reshape(t_steps, 63)
    out[:, 195:258] = lh.reshape(t_steps, 63)
    return out


def normalize_sequence(seq: np.ndarray, force_mirror: bool = False) -> np.ndarray:
    """
    Align orientation and apply deterministic shoulder-midpoint centering + shoulder-width scaling.

    - Auto-aligns horizontally inverted cameras (pose[11].x < pose[12].x) or explicit force_mirror.
    - Centers pose, left hand, and right hand x/y around the shoulder midpoint (pose 11 & 12)
      and divides by 2D shoulder width so predictions are invariant to camera position & distance.
    - Scales z relative to shoulder width and clips extreme depth outliers.
    - Zeros lower-body pose landmarks 25..32 (off-screen in seated webcams) while preserving (T, 258).
    - Preserves zero-filled missing hands as exact 0.0.
    """
    arr = align_sequence_orientation(seq, force_mirror=force_mirror)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected shape (T, {FEATURE_DIM}), got {arr.shape}")

    out = arr.copy()
    t_steps = out.shape[0]
    pose = out[:, :132].reshape(t_steps, POSE_LANDMARK_COUNT, 4)
    lh = out[:, 132:195].reshape(t_steps, HAND_LANDMARK_COUNT, 3)
    rh = out[:, 195:258].reshape(t_steps, HAND_LANDMARK_COUNT, 3)

    for t in range(t_steps):
        sh_l = pose[t, 11, :3]
        sh_r = pose[t, 12, :3]
        if float(np.abs(sh_l[:2]).sum()) < 1e-6 and float(np.abs(sh_r[:2]).sum()) < 1e-6:
            pose[t, 25:, :] = 0.0
            continue

        mid_xy = (sh_l[:2] + sh_r[:2]) * np.float32(0.5)
        mid_z = np.float32((sh_l[2] + sh_r[2]) * 0.5)
        sh_w = float(np.linalg.norm(sh_l[:2] - sh_r[:2]))
        if sh_w < 1e-4:
            sh_w = 0.25
        scale = np.float32(sh_w)

        pose[t, :25, :2] = (pose[t, :25, :2] - mid_xy) / scale
        pose[t, :25, 2] = np.clip((pose[t, :25, 2] - mid_z) / (scale * np.float32(4.0)), -3.0, 3.0)
        pose[t, 25:, :] = 0.0

        if float(np.abs(lh[t]).sum()) > 1e-6:
            lh[t, :, :2] = (lh[t, :, :2] - mid_xy) / scale
            lh[t, :, 2] = np.clip(lh[t, :, 2] / scale, -3.0, 3.0)

        if float(np.abs(rh[t]).sum()) > 1e-6:
            rh[t, :, :2] = (rh[t, :, :2] - mid_xy) / scale
            rh[t, :, 2] = np.clip(rh[t, :, 2] / scale, -3.0, 3.0)

    out[:, :132] = pose.reshape(t_steps, 132)
    out[:, 132:195] = lh.reshape(t_steps, 63)
    out[:, 195:258] = rh.reshape(t_steps, 63)
    return out


def get_feature_spec() -> Dict[str, Any]:
    """Return the 1-to-1 feature layout specification (T=60, F=258)."""
    return {
        "dataset_source": "https://github.com/Swaroop-Srisailam/Continuous-Indian-Sign-Language-Recognition.git",
        "dataset_path": "ml/external_isl/Data",
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "dtype": "float32",
        "raw_clip_length": 20,
        "raw_dataset_dtype": "float64",
        "transition_frames": 4,
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "sentence_sign_chains": SENTENCE_SIGN_CHAINS,
        "normalization": {
            "method": "shoulder_midpoint_and_width",
            "orientation_alignment": "auto-unmirror when pose[11].x < pose[12].x (training data has pose[11].x > pose[12].x)",
            "applied_in": "backend/model_service.py & ml/train_transformer.py (frontend sends raw MediaPipe 258-float vectors)",
            "left_shoulder_pose_index": 11,
            "right_shoulder_pose_index": 12,
            "upper_pose_active_landmarks": "0..24 (25..32 zeroed for seated webcam parity)",
            "missing_landmark_fill": 0.0,
        },
        "blocks": [
            {
                "name": "pose",
                "offset": 0,
                "length": 132,
                "num_landmarks": POSE_LANDMARK_COUNT,
                "values_per_landmark": 4,
                "fields": ["x", "y", "z", "visibility"],
                "indices": POSE_INDICES,
                "missing_fill_length": 132,
            },
            {
                "name": "left_hand",
                "offset": 132,
                "length": 63,
                "num_landmarks": HAND_LANDMARK_COUNT,
                "values_per_landmark": 3,
                "fields": ["x", "y", "z"],
                "indices": LEFT_HAND_INDICES,
                "missing_fill_length": 63,
            },
            {
                "name": "right_hand",
                "offset": 195,
                "length": 63,
                "num_landmarks": HAND_LANDMARK_COUNT,
                "values_per_landmark": 3,
                "fields": ["x", "y", "z"],
                "indices": RIGHT_HAND_INDICES,
                "missing_fill_length": 63,
            },
        ],
        "frontend_mediapipe_mapping": {
            "api": "MediaPipe Tasks HolisticLandmarker (VIDEO mode)",
            "sequence_window": "Collect 60 frames (T=60) of 258-float vectors (F=258)",
            "pose_landmarks": "result.poseLandmarks?.[0] -> 33 * [x, y, z, visibility ?? 0.0] at [0..131]",
            "left_hand_landmarks": "result.leftHandLandmarks?.[0] -> 21 * [x, y, z] at [132..194]",
            "right_hand_landmarks": "result.rightHandLandmarks?.[0] -> 21 * [x, y, z] at [195..257]",
        },
    }


def save_feature_spec(spec_path: Path | str = DEFAULT_SPEC_PATH) -> Path:
    """Write feature_spec.json to disk."""
    path = Path(spec_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(get_feature_spec(), indent=2), encoding="utf-8")
    return path


def ensure_holistic_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    """Ensure holistic_landmarker.task exists locally, downloading it if missing."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HOLISTIC_MODEL_URL, path)
    return path


def create_holistic_landmarker(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    running_mode: mp_vision.RunningMode = mp_vision.RunningMode.VIDEO,
) -> HolisticLandmarker:
    """Create a MediaPipe Tasks HolisticLandmarker in VIDEO running mode."""
    resolved_model = ensure_holistic_model(model_path)
    base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
    options = HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    return HolisticLandmarker.create_from_options(options)


def _unwrap_landmarks(landmarks: Any) -> Optional[Sequence[Any]]:
    """Normalize single-person landmark lists returned by HolisticLandmarkerResult."""
    if not landmarks:
        return None
    if isinstance(landmarks[0], (list, tuple)):
        return landmarks[0] if landmarks[0] else None
    return landmarks


def extract_frame_features(result: Any) -> np.ndarray:
    """Extract the 258-float [pose(33x4), left_hand(21x3), right_hand(21x3)] vector."""
    pose_lms = _unwrap_landmarks(getattr(result, "pose_landmarks", None))
    lh_lms = _unwrap_landmarks(getattr(result, "left_hand_landmarks", None))
    rh_lms = _unwrap_landmarks(getattr(result, "right_hand_landmarks", None))

    if pose_lms and len(pose_lms) >= POSE_LANDMARK_COUNT:
        pose = np.array(
            [[lm.x, lm.y, lm.z, float(getattr(lm, "visibility", 0.0) or 0.0)] for lm in pose_lms[:POSE_LANDMARK_COUNT]],
            dtype=np.float32,
        ).reshape(-1)
    else:
        pose = np.zeros(POSE_LANDMARK_COUNT * 4, dtype=np.float32)

    if lh_lms and len(lh_lms) >= HAND_LANDMARK_COUNT:
        lh = np.array(
            [[lm.x, lm.y, lm.z] for lm in lh_lms[:HAND_LANDMARK_COUNT]],
            dtype=np.float32,
        ).reshape(-1)
    else:
        lh = np.zeros(HAND_LANDMARK_COUNT * 3, dtype=np.float32)

    if rh_lms and len(rh_lms) >= HAND_LANDMARK_COUNT:
        rh = np.array(
            [[lm.x, lm.y, lm.z] for lm in rh_lms[:HAND_LANDMARK_COUNT]],
            dtype=np.float32,
        ).reshape(-1)
    else:
        rh = np.zeros(HAND_LANDMARK_COUNT * 3, dtype=np.float32)

    return np.concatenate([pose, lh, rh], axis=0).astype(np.float32)


def resample_or_pad_sequence(
    frames: Sequence[np.ndarray] | np.ndarray,
    target_len: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Deterministically resample or zero-pad a (T, 258) recording to (60, 258)."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected shape (T, {FEATURE_DIM}), got {arr.shape}")

    num_frames = arr.shape[0]
    if num_frames == target_len:
        return arr.astype(np.float32, copy=False)

    if num_frames == 1:
        out = np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
        out[0] = arr[0]
        return out

    src_x = np.arange(num_frames, dtype=np.float32)
    dst_x = np.linspace(0.0, num_frames - 1, num=target_len, dtype=np.float32)
    out = np.empty((target_len, FEATURE_DIM), dtype=np.float32)
    for col in range(FEATURE_DIM):
        out[:, col] = np.interp(dst_x, src_x, arr[:, col])
    return out


def extract_video_features(
    rgb_frames: Sequence[np.ndarray],
    fps: float = 30.0,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> np.ndarray:
    """Run HolisticLandmarker in VIDEO mode on RGB frames and return (60, 258) float32 features."""
    if len(rgb_frames) == 0:
        return np.zeros((SEQUENCE_LENGTH, FEATURE_DIM), dtype=np.float32)

    frame_step_ms = max(1, int(round(1000.0 / max(fps, 1.0))))
    vectors: List[np.ndarray] = []

    with create_holistic_landmarker(model_path=model_path, running_mode=mp_vision.RunningMode.VIDEO) as landmarker:
        for idx, frame in enumerate(rgb_frames):
            rgb = np.ascontiguousarray(frame, dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = idx * frame_step_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            vectors.append(extract_frame_features(result))

    return resample_or_pad_sequence(np.stack(vectors, axis=0), target_len=SEQUENCE_LENGTH)


if __name__ == "__main__":
    saved = save_feature_spec()
    print(f"Saved feature spec to {saved}")
