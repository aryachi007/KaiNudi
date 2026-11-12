"""FastAPI server for continuous ISL recognition, dynamic class expansion, LangGraph + Groq chat, and TTS."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import SUPPORTED_LANGUAGES, settings
from backend.graph import chat_graph
from backend.model_service import model_service

app = FastAPI(
    title="Continuous ISL Sign-to-Speech & Multilingual Assistant API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecognizeAndChatRequest(BaseModel):
    conversation_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)
    keypoints: Optional[List[List[float]]] = Field(
        default=None,
        description="Landmark sequence of shape (T, 258), ideally (60, 258).",
    )
    sequence: Optional[List[List[float]]] = Field(
        default=None,
        description="Alias for keypoints.",
    )
    sample_filename: Optional[str] = Field(
        default=None,
        description="Optional filename from GET /api/v1/sample-sequences for 1-click demo testing.",
    )
    target_lang: Optional[str] = Field(default=None, description="Target output language: en, hi, kn, or ta.")
    language: Optional[str] = Field(default=None, description="Alias for target_lang.")
    mirror: bool = Field(default=False, description="Force horizontal mirroring + left/right hand swap.")


class ChatTextRequest(BaseModel):
    conversation_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)
    text: str = Field(..., min_length=1)
    target_lang: Optional[str] = Field(default=None)
    language: Optional[str] = Field(default=None)


class CalibrateRequest(BaseModel):
    keypoints: Optional[List[List[float]]] = Field(default=None)
    sequence: Optional[List[List[float]]] = Field(default=None)
    new_label: Optional[str] = Field(default=None, description="New or existing ISL sentence label.")
    label: Optional[str] = Field(default=None, description="Alias for new_label.")
    epochs: int = Field(default=15, ge=1, le=30)
    mirror: bool = Field(default=False)


def _validate_language(lang: Optional[str]) -> str:
    cleaned = (lang or "en").lower().strip()
    if cleaned not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{lang}'. Choose one of {sorted(SUPPORTED_LANGUAGES)}.",
        )
    return cleaned


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model_service.is_ready,
        "sequence_length": model_service.seq_len,
        "feature_dim": model_service.feat_dim,
        "normalization": model_service.normalization,
        "num_classes": len(model_service.labels),
        "labels": model_service.labels,
        "supported_languages": sorted(SUPPORTED_LANGUAGES),
        "groq_configured": settings.groq_configured,
        "supabase_configured": settings.supabase_configured,
    }


@app.get("/api/v1/labels")
def get_labels() -> Dict[str, Any]:
    return model_service.get_labels_info()


@app.get("/api/v1/metrics")
def get_metrics() -> Dict[str, Any]:
    try:
        return model_service.get_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/sample-sequences")
def get_sample_sequences(include_data: bool = Query(default=False)) -> Dict[str, Any]:
    return {
        "sequence_length": model_service.seq_len,
        "feature_dim": model_service.feat_dim,
        "labels": model_service.labels,
        "samples": model_service.list_sample_sequences(include_data=include_data),
    }


@app.get("/api/v1/sample-sequences/{filename}")
def get_sample_sequence_detail(filename: str) -> Dict[str, Any]:
    try:
        arr = model_service.load_sample_sequence(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    data = arr.tolist()
    return {
        "filename": filename,
        "shape": list(arr.shape),
        "keypoints": data,
        "sequence": data,
    }


@app.post("/api/v1/calibrate")
def calibrate_sign(req: CalibrateRequest) -> Dict[str, Any]:
    seq_input: Any = req.keypoints if req.keypoints is not None else req.sequence
    if seq_input is None:
        raise HTTPException(status_code=400, detail="Provide 'keypoints' (T x 258).")
    target_label = (req.new_label if req.new_label is not None else req.label) or ""
    if not target_label.strip():
        raise HTTPException(status_code=400, detail="Provide 'new_label' (or 'label').")
    try:
        return model_service.calibrate_sequence(
            seq_input, label=target_label, epochs=req.epochs, force_mirror=req.mirror
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/reset-model")
def reset_model() -> Dict[str, Any]:
    try:
        return model_service.reset_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/recognize-and-chat")
def recognize_and_chat(req: RecognizeAndChatRequest) -> Dict[str, Any]:
    lang = _validate_language(req.target_lang or req.language)
    conv_id = (req.conversation_id or req.session_id or "default").strip() or "default"

    seq_input: Any = req.keypoints if req.keypoints is not None else req.sequence
    if seq_input is None and req.sample_filename:
        try:
            seq_input = model_service.load_sample_sequence(req.sample_filename)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif seq_input is None:
        raise HTTPException(
            status_code=400,
            detail="Provide 'keypoints' (T x 258), 'sequence', or 'sample_filename'.",
        )

    try:
        prediction = model_service.classify_sequence(seq_input, force_mirror=req.mirror)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    graph_out = chat_graph.invoke(
        {
            "conversation_id": conv_id,
            "user_text": prediction["recognized_text"],
            "recognized_text": prediction["recognized_text"],
            "confidence": prediction["confidence"],
            "top3": prediction["top3"],
            "target_lang": lang,
        }
    )

    return {
        "conversation_id": graph_out.get("conversation_id", conv_id),
        "session_id": graph_out.get("conversation_id", conv_id),
        "recognized_text": prediction["recognized_text"],
        "confidence": prediction["confidence"],
        "top3": prediction["top3"],
        "intent": graph_out.get("intent"),
        "reply_en": graph_out.get("reply_en"),
        "localized_reply": graph_out.get("localized_reply"),
        "language": graph_out.get("target_lang", lang),
        "target_lang": graph_out.get("target_lang", lang),
        "audio_b64": graph_out.get("audio_b64", ""),
        "audio_mime": graph_out.get("audio_mime", "audio/mpeg"),
        "model_used": graph_out.get("model_used"),
        "persisted_to_supabase": graph_out.get("persisted_to_supabase", False),
    }


@app.post("/api/v1/chat-text")
def chat_text(req: ChatTextRequest) -> Dict[str, Any]:
    lang = _validate_language(req.target_lang or req.language)
    conv_id = (req.conversation_id or req.session_id or "default").strip() or "default"

    graph_out = chat_graph.invoke(
        {
            "conversation_id": conv_id,
            "user_text": req.text.strip(),
            "recognized_text": None,
            "confidence": None,
            "top3": [],
            "target_lang": lang,
        }
    )

    return {
        "conversation_id": graph_out.get("conversation_id", conv_id),
        "session_id": graph_out.get("conversation_id", conv_id),
        "user_text": req.text.strip(),
        "intent": graph_out.get("intent"),
        "reply_en": graph_out.get("reply_en"),
        "localized_reply": graph_out.get("localized_reply"),
        "language": graph_out.get("target_lang", lang),
        "target_lang": graph_out.get("target_lang", lang),
        "audio_b64": graph_out.get("audio_b64", ""),
        "audio_mime": graph_out.get("audio_mime", "audio/mpeg"),
        "model_used": graph_out.get("model_used"),
        "persisted_to_supabase": graph_out.get("persisted_to_supabase", False),
    }
