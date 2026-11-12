"""6-node LangGraph StateGraph (load_context -> understand -> respond -> localize -> speak -> persist) in strict Direct Sign Translation mode."""

from __future__ import annotations

import base64
import io
import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TypedDict

from groq import Groq
from gtts import gTTS
from langgraph.graph import END, START, StateGraph
from supabase import Client, create_client

from backend.config import (
    FALLBACK_GROQ_MODEL,
    LANGUAGE_NAMES,
    PRIMARY_GROQ_MODEL,
    SUPPORTED_LANGUAGES,
    settings,
)

logger = logging.getLogger(__name__)

# In-memory fallback store so session history works seamlessly before Supabase keys are configured
_IN_MEMORY_SESSIONS: Dict[str, List[Dict[str, str]]] = defaultdict(list)

_SUPABASE_CLIENT: Optional[Client] = None

STRICT_TRANSLATION_SYSTEM_PROMPT = (
    "You are a high-precision, deterministic translation engine. You will receive a detected "
    "Indian Sign Language (ISL) sentence in English. Your ONLY task is to translate this exact "
    "sentence into the specified target language code (e.g., hi for Hindi, kn for Kannada, ta for Tamil). "
    "DO NOT act as a conversational assistant. DO NOT answer questions. DO NOT add filler words, "
    "greetings, or explanations. Output ONLY the translated text."
)


def _get_supabase_client() -> Optional[Client]:
    global _SUPABASE_CLIENT
    if not settings.supabase_configured:
        return None
    if _SUPABASE_CLIENT is None:
        _SUPABASE_CLIENT = create_client(settings.supabase_url, settings.supabase_service_role_key)
    return _SUPABASE_CLIENT


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


def _translate_with_groq(system_prompt: str, user_prompt: str) -> tuple[Optional[str], str]:
    """Call Groq with primary openai/gpt-oss-120b and fallback openai/gpt-oss-20b for direct translation."""
    if not settings.groq_configured:
        return None, "offline-fallback"

    client = Groq(api_key=settings.groq_api_key, timeout=15.0, max_retries=1)
    for model_name in (PRIMARY_GROQ_MODEL, FALLBACK_GROQ_MODEL):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_completion_tokens=256,
                reasoning_effort="low",
            )
            content = (completion.choices[0].message.content or "").strip()
            if content:
                return content, model_name
        except Exception as exc:
            logger.warning("Groq translation failed on %s: %s", model_name, exc)
    return None, "offline-fallback"


_OFFLINE_LOCALIZED: Dict[str, Dict[str, str]] = {
    "hi": {
        "Hi, thank you!": "नमस्ते, धन्यवाद!",
        "Hi, I am cycling.": "नमस्ते, मैं साइकिल चला रहा हूँ।",
        "Thank you for the fish.": "मछली के लिए धन्यवाद।",
        "Hi, look at the plane.": "नमस्ते, हवाई जहाज़ को देखो।",
        "I saw a cow while cycling.": "साइकिल चलाते समय मैंने एक गाय देखी।",
        "Hi, look at the fish.": "नमस्ते, मछली को देखो।",
        "Thank you, have a safe flight.": "धन्यवाद, आपकी उड़ान सुरक्षित हो।",
        "There is a cow and a fish.": "वहाँ एक गाय और एक मछली है।",
    },
    "kn": {
        "Hi, thank you!": "ನಮಸ್ಕಾರ, ಧನ್ಯವಾದಗಳು!",
        "Hi, I am cycling.": "ನಮಸ್ಕಾರ, ನಾನು ಸೈಕಲ್ ತುಳಿಯುತ್ತಿದ್ದೇನೆ.",
        "Thank you for the fish.": "ಮೀನಿಗೆ ಧನ್ಯವಾದಗಳು.",
        "Hi, look at the plane.": "ನಮಸ್ಕಾರ, ವಿಮಾನವನ್ನು ನೋಡಿ.",
        "I saw a cow while cycling.": "ಸೈಕಲ್ ತುಳಿಯುವಾಗ ನಾನು ಒಂದು ಹಸುವನ್ನು ನೋಡಿದೆ.",
        "Hi, look at the fish.": "ನಮಸ್ಕಾರ, ಮೀನನ್ನು ನೋಡಿ.",
        "Thank you, have a safe flight.": "ಧನ್ಯವಾದಗಳು, ನಿಮ್ಮ ವಿಮಾನ ಪ್ರಯಾಣ ಸುರಕ್ಷಿತವಾಗಿರಲಿ.",
        "There is a cow and a fish.": "ಅಲ್ಲಿ ಒಂದು ಹಸು ಮತ್ತು ಒಂದು ಮೀನು ಇದೆ.",
    },
    "ta": {
        "Hi, thank you!": "வணக்கம், நன்றி!",
        "Hi, I am cycling.": "வணக்கம், நான் சைக்கிள் ஓட்டுகிறேன்.",
        "Thank you for the fish.": "மீனுக்கு நன்றி.",
        "Hi, look at the plane.": "வணக்கம், விமானத்தைப் பாருங்கள்.",
        "I saw a cow while cycling.": "சைக்கிள் ஓட்டும்போது நான் ஒரு பசுவைப் பார்த்தேன்.",
        "Hi, look at the fish.": "வணக்கம், மீனைப் பாருங்கள்.",
        "Thank you, have a safe flight.": "நன்றி, உங்கள் விமானப் பயணம் பாதுகாப்பாக அமையட்டும்.",
        "There is a cow and a fish.": "அங்கே ஒரு பசுவும் ஒரு மீனும் உள்ளன.",
    },
}


class ChatGraphState(TypedDict, total=False):
    conversation_id: str
    user_text: str
    recognized_text: Optional[str]
    confidence: Optional[float]
    top3: List[Dict[str, Any]]
    target_lang: str
    history: List[Dict[str, str]]
    intent: str
    understood_text: str
    reply_en: str
    localized_reply: str
    audio_b64: str
    audio_mime: str
    model_used: str
    persisted_to_supabase: bool


def load_context(state: ChatGraphState) -> ChatGraphState:
    """Node 1: Load recent translation session history from Supabase `messages` or memory."""
    conversation_id = (state.get("conversation_id") or "default").strip() or "default"
    history: List[Dict[str, str]] = []

    client = _get_supabase_client()
    if client is not None and _is_valid_uuid(conversation_id):
        try:
            resp = (
                client.table("messages")
                .select("role,content,language,created_at")
                .eq("conversation_id", conversation_id)
                .order("created_at", desc=False)
                .limit(12)
                .execute()
            )
            for row in (resp.data or []):
                history.append(
                    {
                        "role": str(row.get("role", "user")),
                        "content": str(row.get("content", "")),
                    }
                )
        except Exception as exc:
            logger.warning("Supabase load_context fallback to memory: %s", exc)

    if not history:
        history = list(_IN_MEMORY_SESSIONS[conversation_id][-12:])

    target_lang = (state.get("target_lang") or "en").lower().strip()
    if target_lang not in SUPPORTED_LANGUAGES:
        target_lang = "en"

    return {
        "conversation_id": conversation_id,
        "target_lang": target_lang,
        "history": history,
    }


def understand(state: ChatGraphState) -> ChatGraphState:
    """Node 2: Normalize the detected ISL sentence or typed English input for direct translation."""
    raw_text = (state.get("recognized_text") or state.get("user_text") or "").strip()
    return {
        "understood_text": raw_text,
        "intent": "direct_translation",
    }


def respond(state: ChatGraphState) -> ChatGraphState:
    """Node 3: Pass through the exact detected English sentence with zero chatbot generation."""
    understood_text = state.get("understood_text", "").strip()
    target_lang = state.get("target_lang", "en")
    return {
        "reply_en": understood_text,
        "model_used": "english-bypass" if target_lang == "en" else "pending-translation",
    }


def localize(state: ChatGraphState) -> ChatGraphState:
    """Node 4: Bypass LLM for English (en); strictly translate source sentence for hi, kn, or ta."""
    source_en = state.get("reply_en", "").strip()
    target_lang = state.get("target_lang", "en")

    # English (en) LLM bypass: zero Groq call, pass predicted label straight to output & gTTS
    if target_lang == "en" or not source_en:
        return {
            "localized_reply": source_en,
            "model_used": "english-bypass",
        }

    lang_name = LANGUAGE_NAMES.get(target_lang, target_lang)
    user_prompt = f"Target language code: {target_lang} ({lang_name})\nSentence: {source_en}"

    translated, model_used = _translate_with_groq(STRICT_TRANSLATION_SYSTEM_PROMPT, user_prompt)
    if not translated:
        translated = _OFFLINE_LOCALIZED.get(target_lang, {}).get(source_en, source_en)

    return {
        "localized_reply": translated,
        "model_used": model_used,
    }


def speak(state: ChatGraphState) -> ChatGraphState:
    """Node 5: Synthesize the exact target sentence into base64 MP3 audio via gTTS."""
    text = (state.get("localized_reply") or state.get("reply_en") or "").strip()
    lang = state.get("target_lang", "en")

    if not text:
        return {"audio_b64": "", "audio_mime": "audio/mpeg"}

    try:
        tts = gTTS(text=text, lang=lang)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"audio_b64": audio_b64, "audio_mime": "audio/mpeg"}
    except Exception as exc:
        logger.warning("gTTS synthesis failed for lang=%s: %s", lang, exc)
        return {"audio_b64": "", "audio_mime": "audio/mpeg"}


def persist(state: ChatGraphState) -> ChatGraphState:
    """Node 6: Persist detected sign & live translation records to Supabase `messages` table."""
    conversation_id = state.get("conversation_id", "default")
    user_content = state.get("understood_text", "")
    assistant_content = state.get("localized_reply") or state.get("reply_en", "")
    target_lang = state.get("target_lang", "en")

    _IN_MEMORY_SESSIONS[conversation_id].append({"role": "user", "content": user_content})
    _IN_MEMORY_SESSIONS[conversation_id].append({"role": "assistant", "content": assistant_content})

    persisted_to_supabase = False
    client = _get_supabase_client()
    if client is not None and _is_valid_uuid(conversation_id):
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            rows = [
                {
                    "conversation_id": conversation_id,
                    "role": "user",
                    "content": user_content,
                    "recognized_text": state.get("recognized_text"),
                    "confidence": state.get("confidence"),
                    "top3": state.get("top3") or [],
                    "language": target_lang,
                    "created_at": now_iso,
                },
                {
                    "conversation_id": conversation_id,
                    "role": "assistant",
                    "content": assistant_content,
                    "reply_en": state.get("reply_en"),
                    "language": target_lang,
                    "audio_b64": state.get("audio_b64", ""),
                    "created_at": now_iso,
                },
            ]
            client.table("messages").insert(rows).execute()
            persisted_to_supabase = True
        except Exception as exc:
            logger.warning("Supabase persist failed (kept in memory): %s", exc)

    return {"persisted_to_supabase": persisted_to_supabase}


def build_chat_graph():
    """Compile the 6-node LangGraph StateGraph."""
    builder = StateGraph(ChatGraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("understand", understand)
    builder.add_node("respond", respond)
    builder.add_node("localize", localize)
    builder.add_node("speak", speak)
    builder.add_node("persist", persist)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "understand")
    builder.add_edge("understand", "respond")
    builder.add_edge("respond", "localize")
    builder.add_edge("localize", "speak")
    builder.add_edge("speak", "persist")
    builder.add_edge("persist", END)

    return builder.compile()


chat_graph = build_chat_graph()
