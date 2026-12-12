"""Text-to-speech synthesis using gTTS (Marathi, Hindi, English)."""

import io
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from gtts import gTTS

SUPPORTED_LANGUAGES = {"mr", "hi", "en"}
API_TIMEOUT_SECONDS = 15
MAX_RETRIES = 1

FRIENDLY_ERRORS = {
    "mr": "माफ करा, आवाज तयार करताना तांत्रिक अडचण आली. कृपया वर दिलेले उत्तर वाचा.",
    "hi": "माफ कीजिए, आवाज़ बनाने में तकनीकी दिक्कत आई। कृपया ऊपर दिया उत्तर पढ़ें।",
    "en": "Sorry, could not generate audio right now. Please read the answer above.",
}


class TTSError(Exception):
    """User-friendly error raised when text-to-speech fails."""


def _synthesize_mp3(text: str, lang: str) -> bytes:
    buf = io.BytesIO()
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def speak(text: str, language: str = "mr") -> bytes:
    """Convert text to MP3 bytes in the selected language with timeout and one retry."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise TTSError(FRIENDLY_ERRORS.get(language, FRIENDLY_ERRORS["en"]))

    lang = language if language in SUPPORTED_LANGUAGES else "en"
    last_error: Exception | None = None

    for _attempt in range(MAX_RETRIES + 1):
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_synthesize_mp3, clean_text, lang)
                mp3_bytes = future.result(timeout=API_TIMEOUT_SECONDS)
            if mp3_bytes:
                return mp3_bytes
            last_error = ValueError("Empty MP3 output from gTTS")
        except (FuturesTimeoutError, Exception) as exc:
            last_error = exc

    raise TTSError(FRIENDLY_ERRORS.get(language, FRIENDLY_ERRORS["en"])) from last_error
