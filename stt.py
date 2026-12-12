"""Speech-to-text transcription using Groq Whisper (swappable to OpenAI)."""

import io
import os
import wave

from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

load_dotenv()

STT_PROVIDER = os.getenv("STT_PROVIDER", "groq").lower()
GROQ_MODEL = "whisper-large-v3"
OPENAI_MODEL = "whisper-1"
API_TIMEOUT_SECONDS = 15.0
MAX_RETRIES = 1
MIN_AUDIO_BYTES = 1000
MAX_AUDIO_SECONDS = 30.0
MAX_AUDIO_BYTES = 10 * 1024 * 1024

EMPTY_AUDIO_MESSAGES = {
    "mr": "आवाज स्पष्ट ऐकू आला नाही. कृपया पुन्हा एकदा स्पष्ट बोला.",
    "hi": "आवाज़ साफ सुनाई नहीं दी। कृपया एक बार फिर साफ बोलें।",
    "en": "Could not hear clearly. Please try speaking again.",
}

AUDIO_TOO_LONG_MESSAGES = {
    "mr": "ऑडिओ ३० सेकंदांपेक्षा मोठा आहे. कृपया ३० सेकंदांच्या आत छोटा प्रश्न विचारा.",
    "hi": "ऑडियो 30 सेकंड से लंबा है। कृपया 30 सेकंड से कम का छोटा सवाल पूछें।",
    "en": "Audio is longer than 30 seconds. Please keep your recording under 30 seconds.",
}

FRIENDLY_ERRORS = {
    "mr": "माफ करा, आवाज ओळखताना तांत्रिक अडचण आली. कृपया पुन्हा प्रयत्न करा.",
    "hi": "माफ कीजिए, आवाज़ समझने में तकनीकी दिक्कत आई। कृपया फिर से प्रयास करें।",
    "en": "Sorry, there was a technical issue transcribing your audio. Please try again.",
}


class STTError(Exception):
    """User-friendly error raised when speech-to-text fails or audio is empty."""


def _get_secret(name: str) -> str | None:
    """Read a key from environment variables or Streamlit secrets."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st

        val = st.secrets.get(name)
        if val:
            return str(val)
    except Exception:
        pass
    return None


def _transcribe_groq(audio_bytes: bytes, language: str) -> str:
    api_key = _get_secret("GROQ_API_KEY")
    if not api_key:
        raise STTError("GROQ_API_KEY is not configured. Add it to .env or Streamlit secrets.")

    client = Groq(api_key=api_key, timeout=API_TIMEOUT_SECONDS)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "audio.wav" if audio_bytes[:4] == b"RIFF" else "audio.mp3"

    result = client.audio.transcriptions.create(
        file=audio_file,
        model=GROQ_MODEL,
        language=language,
        response_format="text",
    )
    return result.strip() if isinstance(result, str) else (getattr(result, "text", "") or "").strip()


def _transcribe_openai(audio_bytes: bytes, language: str) -> str:
    api_key = _get_secret("OPENAI_API_KEY")
    if not api_key:
        raise STTError("OPENAI_API_KEY is not configured. Add it to .env or Streamlit secrets.")

    client = OpenAI(api_key=api_key, timeout=API_TIMEOUT_SECONDS)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "audio.wav" if audio_bytes[:4] == b"RIFF" else "audio.mp3"

    result = client.audio.transcriptions.create(
        file=audio_file,
        model=OPENAI_MODEL,
        language=language,
        response_format="text",
    )
    return result.strip() if isinstance(result, str) else (getattr(result, "text", "") or "").strip()


def _validate_audio(audio_bytes: bytes, language: str) -> None:
    """Validate audio size and duration (<= 30s) in memory."""
    if not audio_bytes or len(audio_bytes) < MIN_AUDIO_BYTES:
        raise STTError(EMPTY_AUDIO_MESSAGES.get(language, EMPTY_AUDIO_MESSAGES["en"]))
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise STTError(AUDIO_TOO_LONG_MESSAGES.get(language, AUDIO_TOO_LONG_MESSAGES["en"]))

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            num_frames = wav_file.getnframes()
            if frame_rate > 0:
                duration = num_frames / float(frame_rate)
                if duration > MAX_AUDIO_SECONDS:
                    raise STTError(
                        AUDIO_TOO_LONG_MESSAGES.get(language, AUDIO_TOO_LONG_MESSAGES["en"])
                    )
    except wave.Error:
        # Non-WAV formats (if any) still respect MAX_AUDIO_BYTES above
        pass


def transcribe(
    audio_bytes: bytes,
    language: str = "mr",
    provider: str | None = None,
) -> str:
    """Transcribe audio bytes to text using Groq Whisper large-v3 or OpenAI whisper-1."""
    _validate_audio(audio_bytes, language)

    active_provider = (provider or _get_secret("STT_PROVIDER") or STT_PROVIDER).lower()
    transcribe_fn = _transcribe_openai if active_provider == "openai" else _transcribe_groq

    last_error: Exception | None = None
    for _attempt in range(MAX_RETRIES + 1):
        try:
            text = transcribe_fn(audio_bytes, language)
            if text:
                return text
            raise STTError(EMPTY_AUDIO_MESSAGES.get(language, EMPTY_AUDIO_MESSAGES["en"]))
        except STTError as exc:
            # Propagate missing API key or empty audio directly on first hit
            if "is not configured" in str(exc):
                raise
            last_error = exc
        except Exception as exc:
            last_error = exc

    if isinstance(last_error, STTError):
        raise last_error
    raise STTError(FRIENDLY_ERRORS.get(language, FRIENDLY_ERRORS["en"])) from last_error
