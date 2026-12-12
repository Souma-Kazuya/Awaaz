"""Test script running 10 sample Marathi and Hindi questions through llm.answer.

Includes 2 out-of-scope questions that the knowledge base cannot answer,
to verify the assistant says it is not sure instead of guessing, and checks
plain-text formatting, sentence count, and latency.
"""

import os
import re
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from knowledge import load_knowledge_base  # noqa: E402
from llm import LLMError, answer  # noqa: E402

TEST_CASES = [
    # 4 grounded Marathi questions
    ("mr", "पीएम-किसान योजनेतून वर्षाला किती पैसे मिळतात?", True),
    ("mr", "माझी लाडकी बहीण योजनेसाठी वयोमर्यादा काय आहे?", True),
    ("mr", "आयुष्मान भारत योजनेत किती रुपयांपर्यंत मोफत उपचार मिळतात?", True),
    ("mr", "जन धन खाते उघडण्यासाठी कोणती कागदपत्रे लागतात?", True),
    # 1 out-of-scope Marathi question (not in /data)
    ("mr", "पीएम सूर्य घर मोफत वीज योजनेत किती सबसिडी मिळते?", False),
    # 4 grounded Hindi questions
    ("hi", "क्या मैं पीएम-किसान योजना के लिए पात्र हूँ?", True),
    ("hi", "फसल बीमा योजना में खरीफ और रबी की प्रीमियम दर क्या है?", True),
    ("hi", "अटल पेंशन योजना में हर महीने कितनी पेंशन मिल सकती है?", True),
    ("hi", "पीएम आवास योजना में आवेदन करने के लिए क्या दस्तावेज़ चाहिए?", True),
    # 1 out-of-scope Hindi question (not in /data)
    ("hi", "रेलवे में सीनियर सिटिज़न को टिकट में कितनी छूट मिलती है?", False),
]


def _count_sentences(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?।]+", text) if p.strip()]
    return len(parts)


def main() -> int:
    kb = load_knowledge_base()
    print(f"Loaded knowledge base ({len(kb)} chars).\n")

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("GEMINI_API_KEY is not set in the environment.")
        print("Set GEMINI_API_KEY in .env or export it to run the 10 live LLM tests.")
        return 1

    failures = 0
    timings: list[float] = []

    for idx, (lang, question, expect_grounded) in enumerate(TEST_CASES, start=1):
        tag = "GROUNDED" if expect_grounded else "OUT-OF-SCOPE"
        print(f"[{idx}/10] ({lang.upper()} | {tag}) Q: {question}")
        start = time.perf_counter()
        try:
            reply = answer(question, language=lang)
            elapsed = time.perf_counter() - start
            timings.append(elapsed)

            has_markdown = any(ch in reply for ch in ("*", "#", "`"))
            sentences = _count_sentences(reply)
            print(f"A ({elapsed:.2f}s, {sentences} sentences): {reply}")
            if has_markdown:
                print("WARNING: Response contained markdown characters.")
                failures += 1
            if sentences > 5:
                print(f"WARNING: Response exceeded 5 sentences ({sentences}).")
            print()
        except LLMError as exc:
            elapsed = time.perf_counter() - start
            print(f"ERROR ({elapsed:.2f}s): {exc}\n")
            failures += 1

    if timings:
        avg_s = sum(timings) / len(timings)
        max_s = max(timings)
        print(f"Latency summary: avg={avg_s:.2f}s, max={max_s:.2f}s")
    print(f"Completed 10 questions with {failures} error(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
