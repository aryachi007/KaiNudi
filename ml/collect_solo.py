"""Solo webcam recorder for 10 continuous ISL sentences (12 clips each) using HolisticLandmarker."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision

from features import (
    DEFAULT_MODEL_PATH,
    POSE_INDICES,
    SEQUENCE_LENGTH,
    create_holistic_landmarker,
    extract_frame_features,
    resample_or_pad_sequence,
    save_feature_spec,
)

ISL_SENTENCES: List[str] = [
    "Hello how are you",
    "Where is the nearest hospital",
    "I need help booking a ticket",
    "Please call a doctor",
    "What time does the train leave",
    "How much does this cost",
    "I am looking for the pharmacy",
    "Can you repeat that slowly",
    "Where is the bus stop",
    "Thank you for your help",
]


def sentence_to_slug(sentence: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", sentence.strip().lower()).strip("_")


def _unwrap_landmarks(landmarks: Any) -> Optional[Sequence[Any]]:
    if not landmarks:
        return None
    if isinstance(landmarks[0], (list, tuple)):
        return landmarks[0] if landmarks[0] else None
    return landmarks


def draw_landmarks_mirrored(frame_disp: np.ndarray, result: Any) -> None:
    """Draw detected hands, upper pose, and 43 key face landmarks onto a mirrored preview frame."""
    h, w = frame_disp.shape[:2]

    def _draw_points(lms: Optional[Sequence[Any]], indices: Optional[Sequence[int]], color: tuple[int, int, int], radius: int = 3) -> None:
        if not lms:
            return
        pts = indices if indices is not None else range(len(lms))
        for idx in pts:
            if idx >= len(lms):
                continue
            lm = lms[idx]
            cx = int((1.0 - lm.x) * w)
            cy = int(lm.y * h)
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(frame_disp, (cx, cy), radius, color, -1)

    _draw_points(_unwrap_landmarks(getattr(result, "pose_landmarks", None)), POSE_INDICES, (255, 190, 0), 3)
    _draw_points(_unwrap_landmarks(getattr(result, "left_hand_landmarks", None)), None, (0, 255, 120), 4)
    _draw_points(_unwrap_landmarks(getattr(result, "right_hand_landmarks", None)), None, (0, 165, 255), 4)


def draw_hud_banner(
    frame: np.ndarray,
    sentence_idx: int,
    sentence: str,
    recorded_count: int,
    clips_per_sentence: int,
    status_text: str,
    status_color: tuple[int, int, int],
    countdown_val: Optional[int] = None,
    record_progress: Optional[float] = None,
) -> None:
    """Render clean high-contrast status HUD and countdown overlay."""
    h, w = frame.shape[:2]

    # Top dark translucent bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 115), (15, 20, 30), -1)
    cv2.rectangle(overlay, (0, h - 55), (w, h), (15, 20, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        f"Sentence {sentence_idx + 1}/{len(ISL_SENTENCES)}: {sentence}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Clips Saved: {recorded_count} / {clips_per_sentence}",
        (20, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 230, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        status_text,
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
        cv2.LINE_AA,
    )

    # Bottom controls legend
    cv2.putText(
        frame,
        "[SPACE] Start Countdown   [R] Redo Last   [N/P] Next/Prev Sentence   [Q] Quit",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    if countdown_val is not None:
        text = str(countdown_val)
        font_scale = 4.5
        thickness = 10
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cx, cy = (w - tw) // 2, (h + th) // 2
        cv2.circle(frame, (w // 2, h // 2), 95, (0, 0, 0), -1)
        cv2.circle(frame, (w // 2, h // 2), 95, (0, 215, 255), 5)
        cv2.putText(frame, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 215, 255), thickness, cv2.LINE_AA)

    if record_progress is not None:
        bar_w = int(w * 0.6)
        bar_x = (w - bar_w) // 2
        bar_y = h - 85
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), (50, 50, 50), -1)
        fill_w = int(bar_w * min(max(record_progress, 0.0), 1.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + 18), (0, 0, 255), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), (255, 255, 255), 2)
        cv2.circle(frame, (w - 45, 45), 14, (0, 0, 255), -1)


def count_existing_clips(class_dir: Path) -> List[Path]:
    class_dir.mkdir(parents=True, exist_ok=True)
    return sorted(class_dir.glob("clip_*.npy"))


def next_clip_path(class_dir: Path) -> Path:
    existing = count_existing_clips(class_dir)
    max_num = 0
    for p in existing:
        m = re.match(r"clip_(\d+)\.npy$", p.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return class_dir / f"clip_{max_num + 1:02d}.npy"


def run_collector(
    data_dir: Path,
    camera_index: int,
    clips_per_sentence: int,
    countdown_sec: float,
    record_frames: int,
    model_path: Path,
) -> None:
    save_feature_spec()
    data_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    sentence_idx = 0
    # Start on first incomplete sentence if resuming
    for idx, sent in enumerate(ISL_SENTENCES):
        if len(count_existing_clips(data_dir / sentence_to_slug(sent))) < clips_per_sentence:
            sentence_idx = idx
            break

    state = "IDLE"  # IDLE | COUNTDOWN | RECORDING
    countdown_start = 0.0
    recorded_vectors: List[np.ndarray] = []
    last_saved_path: Optional[Path] = None
    last_ts_ms = -1
    t0 = time.perf_counter()

    window_name = "ISL Solo Collector (HolisticLandmarker VIDEO)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with create_holistic_landmarker(model_path=model_path, running_mode=mp_vision.RunningMode.VIDEO) as landmarker:
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                # Monotonic timestamp in ms required by MediaPipe VIDEO mode
                ts_ms = int((time.perf_counter() - t0) * 1000.0)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                # Run HolisticLandmarker on unflipped RGB frame to preserve true left/right handedness
                frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                # Display mirrored preview for natural solo recording
                disp = cv2.flip(frame_bgr, 1)
                draw_landmarks_mirrored(disp, result)

                sentence = ISL_SENTENCES[sentence_idx]
                class_dir = data_dir / sentence_to_slug(sentence)
                existing_clips = count_existing_clips(class_dir)
                recorded_count = len(existing_clips)

                countdown_val: Optional[int] = None
                progress: Optional[float] = None

                if state == "IDLE":
                    if recorded_count >= clips_per_sentence:
                        status_text = "Sentence COMPLETE! Press [N] for next sentence or [R] to redo last."
                        status_color = (100, 255, 140)
                    else:
                        status_text = "READY - Press [SPACE] to start countdown"
                        status_color = (0, 230, 255)

                elif state == "COUNTDOWN":
                    elapsed = time.perf_counter() - countdown_start
                    remaining = countdown_sec - elapsed
                    if remaining > 0:
                        countdown_val = int(np.ceil(remaining))
                        status_text = f"GET READY... starting in {countdown_val}s"
                        status_color = (0, 215, 255)
                    else:
                        state = "RECORDING"
                        recorded_vectors = []
                        status_text = f"RECORDING... Perform: '{sentence}'"
                        status_color = (0, 80, 255)

                if state == "RECORDING":
                    vec = extract_frame_features(result)
                    recorded_vectors.append(vec)
                    progress = len(recorded_vectors) / float(record_frames)
                    status_text = f"RECORDING ({len(recorded_vectors)}/{record_frames} frames)..."
                    status_color = (0, 80, 255)

                    if len(recorded_vectors) >= record_frames:
                        seq = resample_or_pad_sequence(
                            np.stack(recorded_vectors, axis=0),
                            target_len=SEQUENCE_LENGTH,
                        )
                        out_path = next_clip_path(class_dir)
                        np.save(out_path, seq)
                        last_saved_path = out_path
                        recorded_vectors = []
                        state = "IDLE"
                        recorded_count = len(count_existing_clips(class_dir))
                        print(f"Saved {out_path} | shape={seq.shape}")

                        # Auto-advance to next sentence once 12 clips are reached
                        if recorded_count >= clips_per_sentence and sentence_idx < len(ISL_SENTENCES) - 1:
                            sentence_idx += 1

                draw_hud_banner(
                    frame=disp,
                    sentence_idx=sentence_idx,
                    sentence=ISL_SENTENCES[sentence_idx],
                    recorded_count=len(count_existing_clips(data_dir / sentence_to_slug(ISL_SENTENCES[sentence_idx]))),
                    clips_per_sentence=clips_per_sentence,
                    status_text=status_text,
                    status_color=status_color,
                    countdown_val=countdown_val,
                    record_progress=progress,
                )

                cv2.imshow(window_name, disp)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    break
                elif key == ord(" ") and state == "IDLE":
                    if len(count_existing_clips(data_dir / sentence_to_slug(ISL_SENTENCES[sentence_idx]))) < clips_per_sentence:
                        state = "COUNTDOWN"
                        countdown_start = time.perf_counter()
                elif key in (ord("r"), ord("R")) and state == "IDLE":
                    current_dir = data_dir / sentence_to_slug(ISL_SENTENCES[sentence_idx])
                    clips = count_existing_clips(current_dir)
                    target_del = last_saved_path if (last_saved_path and last_saved_path.exists() and last_saved_path.parent == current_dir) else (clips[-1] if clips else None)
                    if target_del is not None:
                        target_del.unlink()
                        print(f"Deleted {target_del} for re-recording.")
                        last_saved_path = None
                elif key in (ord("n"), ord("N")) and state == "IDLE":
                    sentence_idx = (sentence_idx + 1) % len(ISL_SENTENCES)
                elif key in (ord("p"), ord("P")) and state == "IDLE":
                    sentence_idx = (sentence_idx - 1) % len(ISL_SENTENCES)
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 12 clips each for 10 continuous ISL sentences.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--clips-per-sentence", type=int, default=12)
    parser.add_argument("--countdown", type=float, default=3.0)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    run_collector(
        data_dir=args.data_dir,
        camera_index=args.camera,
        clips_per_sentence=args.clips_per_sentence,
        countdown_sec=args.countdown,
        record_frames=args.frames,
        model_path=args.model_path,
    )


if __name__ == "__main__":
    main()

