# 🎙️ Awaaz — Voice Assistant for Government Schemes (Marathi & Hindi)

**Awaaz** is a voice-first Streamlit assistant that helps farmers and rural citizens ask questions about Indian government welfare schemes in **Marathi**, **Hindi**, or **English** and hear short, simple, grounded answers aloud.

---

## Problem
Millions of eligible citizens miss out on government welfare schemes because official portals are text-heavy, mostly in English, and hard to navigate on a phone. Reading long PDFs or complex eligibility rules is a major barrier for farmers and villagers.

## Who It Helps
- Farmers, rural households, and women in India (especially Maharashtra and Hindi-speaking states) who prefer **speaking** in Marathi or Hindi rather than reading English web forms.
- Village-level helpers (CSC operators, Anganwadi workers, family members) checking scheme eligibility and required documents quickly.

## Screenshot
> _Screenshot placeholder: run the app locally or deploy to Streamlit Community Cloud and add a screenshot here (e.g., `![Awaaz UI](screenshot.png)`)._

## Live Link
> _Live link placeholder: deploy on [Streamlit Community Cloud](https://share.streamlit.io/) and paste your public app URL here._

---

## How It Works
```
User Voice (Marathi / Hindi / English)
   │
   ▼  st.audio_input (or text fallback)
[stt.py]  ──► Groq Whisper large-v3 (swappable to OpenAI whisper-1)
   │
   ▼  Transcript shown on screen
[llm.py]  ──► Google Gemini (gemini-2.5-flash) + /data/*.md fact sheets
   │
   ▼  Plain-text answer (<= 4 short sentences + 1 next step)
[tts.py]  ──► gTTS (mr / hi / en) -> MP3 autoplayed in Streamlit
```

1. **Pick a language** (Marathi, Hindi, or English) in the sidebar.
2. **Speak** using the microphone (`st.audio_input`) or type a question.
3. **Transcribe:** `stt.transcribe` sends the audio to Whisper and displays what was heard.
4. **Grounded Answer:** `llm.answer` sends the question, chat history, and all official scheme fact sheets from `data/*.md` to Gemini with strict grounding rules (never guess amounts, dates, or eligibility).
5. **Speak Aloud:** `tts.speak` converts the answer to MP3 using gTTS and autoplays it alongside the text.

---

## Models & Stack
- **UI:** Streamlit (`>=1.39` for `st.audio_input`)
- **Speech-to-Text:** Groq `whisper-large-v3` (swappable to OpenAI `whisper-1` via `STT_PROVIDER=openai`)
- **LLM:** Google Gemini `gemini-2.5-flash` (`MODEL_NAME` constant in `llm.py`)
- **Text-to-Speech:** `gTTS` (`mr`, `hi`, `en`)
- **Knowledge Base:** 8 curated Markdown fact sheets in `data/` sourced from official `.gov.in` portals (`pmkisan.gov.in`, `pmjay.gov.in`, `pmaymis.gov.in`, `pmayg.nic.in`, `ladakibahin.maharashtra.gov.in`, `pmfby.gov.in`, `jansuraksha.gov.in`, `pmjdy.gov.in`, `myscheme.gov.in`).

---

## How to Run Locally

1. **Clone the repository and create a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure API keys:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

4. **Run the 10-question Marathi/Hindi grounding test:**
   ```bash
   python test_questions.py
   ```

### Deploying to Streamlit Community Cloud
1. Push this repository to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io/) pointing to `app.py`.
3. Add `GEMINI_API_KEY` and `GROQ_API_KEY` in **App Settings → Secrets**.

---

## Limitations
- **Static knowledge base:** Fact sheets in `data/` were checked on **2026-12-12**; scheme deadlines, income limits, or portal links can change, so users must always confirm on the official government website.
- **Limited scheme coverage:** Only covers 7 major schemes plus a general application guide; questions about other schemes will receive an "I am not sure" response pointing to official portals.
- **Audio & network dependency:** Requires an active internet connection for Whisper, Gemini, and gTTS; background noise or heavy regional accents may affect transcription accuracy.
- **Information only:** Awaaz does not submit applications or check personal beneficiary status on government portals.
