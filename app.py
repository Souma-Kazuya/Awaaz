"""Awaaz — Voice assistant for Indian government schemes in Marathi, Hindi, and English."""

import hashlib
import time
import streamlit as st

from llm import MAX_QUESTION_CHARS, LLMError, answer
from stt import STTError, transcribe
from tts import TTSError, speak

MAX_REQUESTS_PER_HOUR = 15
RATE_LIMIT_WINDOW_SECONDS = 3600

st.set_page_config(
    page_title="Awaaz — Government Scheme Voice Assistant",
    page_icon="🎙️",
    layout="centered",
)

LANGUAGES = {
    "मराठी (Marathi)": "mr",
    "हिन्दी (Hindi)": "hi",
    "English": "en",
}

UI_TEXT = {
    "mr": {
        "title": "आवाज (Awaaz)",
        "subtitle": "सरकारी योजनांची माहिती तुमच्या भाषेत — बोला किंवा लिहा आणि सोपे उत्तर ऐका.",
        "voice_label": "माइकवर प्रश्न विचारा:",
        "text_placeholder": "किंवा तुमचा प्रश्न येथे लिहा...",
        "examples_header": "उदाहरण प्रश्न (क्लिक करा):",
        "examples": [
            "पीएम-किसान योजनेसाठी मी पात्र आहे का?",
            "माझी लाडकी बहीण योजनेत किती रुपये मिळतात?",
            "आयुष्मान भारत कार्डसाठी कोणती कागदपत्रे लागतात?",
        ],
        "heard_prefix": "तुम्ही विचारले:",
        "thinking": "उत्तर शोधत आहे...",
        "transcribing": "तुमचा आवाज ऐकत आहे...",
        "clear_chat": "चर्चा साफ करा",
        "disclaimer": "टीप: ही माहिती केवळ मार्गदर्शनासाठी आहे; कृपया अधिकृत सरकारी वेबसाइटवर खात्री करा. (Information only; confirm on the official website.)",
        "privacy_notice": "कृपया वैयक्तिक ओळखपत्र (आधार), फोन नंबर किंवा बँक तपशील शेअर करू नका. (Don't share personal IDs, phone numbers or bank details.)",
        "rate_limit": "तुम्ही एका तासात १५ प्रश्नांची मर्यादा पूर्ण केली आहे. कृपया थोड्या वेळाने पुन्हा प्रयत्न करा.",
        "too_long": "कृपया तुमचा प्रश्न ५०० अक्षरांपेक्षा लहान ठेवा.",
    },
    "hi": {
        "title": "आवाज़ (Awaaz)",
        "subtitle": "सरकारी योजनाओं की जानकारी अपनी भाषा में — बोलें या लिखें और आसान जवाब सुनें।",
        "voice_label": "माइक पर अपना सवाल बोलें:",
        "text_placeholder": "या अपना सवाल यहाँ लिखें...",
        "examples_header": "उदाहरण सवाल (क्लिक करें):",
        "examples": [
            "क्या मैं पीएम-किसान योजना के लिए पात्र हूँ?",
            "आयुष्मान भारत योजना में कितना इलाज मुफ्त मिलता है?",
            "फसल बीमा योजना के लिए कौन से दस्तावेज़ चाहिए?",
        ],
        "heard_prefix": "आपने पूछा:",
        "thinking": "जवाब तैयार किया जा रहा है...",
        "transcribing": "आपकी आवाज़ सुनी जा रही है...",
        "clear_chat": "चैट साफ़ करें",
        "disclaimer": "सूचना: यह जानकारी केवल मार्गदर्शन के लिए है; कृपया आधिकारिक सरकारी वेबसाइट पर पुष्टि करें। (Information only; confirm on the official website.)",
        "privacy_notice": "कृपया व्यक्तिगत पहचान पत्र (आधार), फ़ोन नंबर या बैंक विवरण साझा न करें। (Don't share personal IDs, phone numbers or bank details.)",
        "rate_limit": "आपने एक घंटे में 15 सवालों की सीमा पूरी कर ली है। कृपया थोड़ी देर बाद फिर प्रयास करें।",
        "too_long": "कृपया अपना सवाल 500 अक्षरों से कम रखें।",
    },
    "en": {
        "title": "Awaaz",
        "subtitle": "Government scheme information in your language — speak or type and hear a simple answer.",
        "voice_label": "Ask your question by voice:",
        "text_placeholder": "Or type your question here...",
        "examples_header": "Try an example question:",
        "examples": [
            "Am I eligible for PM-Kisan?",
            "What documents do I need for Ayushman Bharat?",
            "How much pension do I get in Atal Pension Yojana?",
        ],
        "heard_prefix": "You asked:",
        "thinking": "Finding the answer...",
        "transcribing": "Listening to your audio...",
        "clear_chat": "Clear chat",
        "disclaimer": "Information only; confirm on the official website.",
        "privacy_notice": "Don't share personal IDs, phone numbers or bank details.",
        "rate_limit": "You have reached the limit of 15 questions per hour. Please try again later.",
        "too_long": "Please keep your question under 500 characters.",
    },
}

SCHEMES_LIST = [
    "PM-Kisan (पीएम-किसान)",
    "Ayushman Bharat PM-JAY (आयुष्मान भारत)",
    "PM Awas Yojana (पीएम आवास योजना)",
    "Ladki Bahin Maharashtra (लाडकी बहीण)",
    "PM Fasal Bima Yojana (पीक विमा / फसल बीमा)",
    "Atal Pension Yojana (अटल पेन्शन)",
    "Jan Dhan Yojana (जन धन योजना)",
    "How to Apply & Documents (अर्ज प्रक्रिया)",
]

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "request_timestamps" not in st.session_state:
    st.session_state.request_timestamps = []


def _check_and_record_rate_limit() -> bool:
    """Allow up to MAX_REQUESTS_PER_HOUR requests per session per hour."""
    now = time.time()
    recent = [
        ts for ts in st.session_state.request_timestamps
        if now - ts < RATE_LIMIT_WINDOW_SECONDS
    ]
    st.session_state.request_timestamps = recent
    if len(recent) >= MAX_REQUESTS_PER_HOUR:
        return False
    st.session_state.request_timestamps.append(now)
    return True

# Sidebar: language selection, covered schemes, clear chat
with st.sidebar:
    st.header("⚙️ Settings / भाषा")
    selected_label = st.selectbox("Select Language / भाषा निवडा / भाषा चुनें", list(LANGUAGES.keys()))
    lang_code = LANGUAGES[selected_label]
    t = UI_TEXT[lang_code]

    if st.button(t["clear_chat"], use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_audio_hash = None
        st.session_state.pending_question = None
        st.rerun()

    st.divider()
    st.subheader("📋 Covered Schemes")
    for scheme in SCHEMES_LIST:
        st.caption(f"• {scheme}")

# Header, Disclaimer & Privacy Notice
st.title(f"🎙️ {t['title']}")
st.write(t["subtitle"])
st.info(t["disclaimer"])
st.caption(f"🔒 {t['privacy_notice']}")

# Example question buttons
st.caption(t["examples_header"])
cols = st.columns(len(t["examples"]))
for idx, example in enumerate(t["examples"]):
    if cols[idx].button(example, key=f"ex_{lang_code}_{idx}", use_container_width=True):
        st.session_state.pending_question = example

# Render existing chat history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("audio"):
            is_latest = i == len(st.session_state.messages) - 1
            st.audio(msg["audio"], format="audio/mp3", autoplay=is_latest)

# Voice input & text fallback
audio_value = st.audio_input(t["voice_label"])
text_value = st.chat_input(t["text_placeholder"])

question_to_process: str | None = None
transcript_shown = False

if st.session_state.pending_question:
    if _check_and_record_rate_limit():
        question_to_process = st.session_state.pending_question
    else:
        st.warning(t["rate_limit"])
    st.session_state.pending_question = None
elif text_value:
    trimmed = text_value.strip()
    if len(trimmed) > MAX_QUESTION_CHARS:
        st.warning(t["too_long"])
    elif not _check_and_record_rate_limit():
        st.warning(t["rate_limit"])
    else:
        question_to_process = trimmed
elif audio_value is not None:
    audio_bytes = audio_value.getvalue()
    audio_hash = hashlib.md5(audio_bytes).hexdigest()
    if audio_hash != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = audio_hash
        if not _check_and_record_rate_limit():
            st.warning(t["rate_limit"])
        else:
            with st.spinner(t["transcribing"]):
                try:
                    transcript = transcribe(audio_bytes, language=lang_code)
                    if len(transcript) > MAX_QUESTION_CHARS:
                        st.warning(t["too_long"])
                    else:
                        question_to_process = transcript
                        transcript_shown = True
                except STTError as exc:
                    st.warning(str(exc))

if question_to_process:
    # Show user message (and transcript indicator if from voice)
    with st.chat_message("user"):
        if transcript_shown:
            st.caption(f"🗣️ {t['heard_prefix']}")
        st.write(question_to_process)

    history_for_llm = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question_to_process})

    with st.chat_message("assistant"):
        with st.spinner(t["thinking"]):
            try:
                reply_text = answer(
                    question=question_to_process,
                    language=lang_code,
                    history=history_for_llm,
                )
            except LLMError as exc:
                st.error(str(exc))
                st.session_state.messages.pop()  # Don't keep failed turn in history
                st.stop()

        st.write(reply_text)

        audio_mp3: bytes | None = None
        try:
            audio_mp3 = speak(reply_text, language=lang_code)
            st.audio(audio_mp3, format="audio/mp3", autoplay=True)
        except TTSError as exc:
            st.warning(str(exc))

        st.session_state.messages.append(
            {"role": "assistant", "content": reply_text, "audio": audio_mp3}
        )
