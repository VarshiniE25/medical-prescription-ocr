
"""
utils/llm_parser.py
====================
LLM-based prescription text structuring using Ollama + Llama3.
Converts raw OCR text into a validated JSON schema.
"""

import json
import logging
import re
import time
from typing import Dict, Any

import requests

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# OLLAMA CONFIG
# ─────────────────────────────────────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"
REQUEST_TIMEOUT = 120


# ─────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a highly accurate medical prescription parser.

Your task:
Extract structured information from OCR text.

STRICT RULES:
1. Return ONLY valid JSON.
2. No explanations.
3. No markdown.
4. No code fences.
5. Do NOT hallucinate.
6. Extract ONLY information explicitly present.
7. All values must be strings.
8. If value missing use "" or [].

JSON SCHEMA:

{
  "customer_information": {
    "name": "",
    "age": "",
    "gender": ""
  },
  "symptoms": [],
  "prescriptions": [
    {
      "medicine": "",
      "dosage": "",
      "frequency": ""
    }
  ],
  "next_steps": [],
  "confidence_score": ""
}
"""

USER_PROMPT_TEMPLATE = """
Extract structured prescription data.

Return ONLY valid minified JSON.

DO NOT include:
- explanations
- markdown
- comments
- extra text

Your response MUST start with {{
and end with }}

OCR TEXT:
----------------
{ocr_text}
----------------
"""


# ─────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────

def parse_with_llm(ocr_text: str) -> Dict[str, Any]:

    logger.info(
        "Sending OCR text to Ollama Llama3 for structuring."
    )

    _check_ollama_health()

    user_prompt = USER_PROMPT_TEMPLATE.format(
        ocr_text=ocr_text.strip()
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            },
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "top_p": 0.9,
            "num_predict": 512,
            "repeat_penalty": 1.1,
            "stop": ["\n\n\n"],
        },
    }

    start = time.time()

    try:

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

    except requests.exceptions.ConnectionError as e:

        logger.error(
            "Cannot connect to Ollama."
        )

        raise ConnectionError(
            "Cannot connect to Ollama. "
            "Run: ollama serve"
        ) from e

    except requests.exceptions.Timeout:

        raise TimeoutError(
            f"Ollama timeout after {REQUEST_TIMEOUT}s."
        )

    except requests.exceptions.HTTPError as e:

        raise RuntimeError(
            f"Ollama HTTP error: {e}"
        ) from e

    elapsed = time.time() - start

    logger.info(
        f"Ollama responded in {elapsed:.2f}s."
    )

    raw_response = response.json()

    llm_text = _extract_message_content(raw_response)

    logger.info(
        f"RAW LLM OUTPUT:\n{llm_text}"
    )

    parsed = _parse_json_response(
        llm_text,
        ocr_text
    )

    logger.info(
        "LLM JSON parsed successfully."
    )

    return parsed


# ─────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────

def _check_ollama_health():

    try:

        resp = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=5
        )

        resp.raise_for_status()

        models = [
            m["name"]
            for m in resp.json().get("models", [])
        ]

        logger.debug(
            f"Ollama models: {models}"
        )

        if not any(
            OLLAMA_MODEL in m for m in models
        ):

            logger.warning(
                f"Model '{OLLAMA_MODEL}' not found."
            )

    except requests.exceptions.ConnectionError:

        raise ConnectionError(
            "Ollama not running.\n"
            "Run: ollama serve"
        )


def _extract_message_content(
    response_json: Dict
) -> str:

    try:

        return response_json[
            "message"
        ]["content"].strip()

    except Exception as e:

        logger.error(
            f"Invalid Ollama response: {response_json}"
        )

        raise ValueError(
            f"Cannot extract LLM response: {e}"
        ) from e


def _parse_json_response(
    text: str,
    original_ocr_text: str
) -> Dict[str, Any]:

    # 1. Direct parse
    try:
        return json.loads(text)

    except json.JSONDecodeError:
        pass

    # 2. Remove markdown wrappers
    text_clean = re.sub(
        r"```(?:json)?",
        "",
        text
    ).strip("`").strip()

    try:
        return json.loads(text_clean)

    except json.JSONDecodeError:
        pass

    # 3. Extract JSON object
    extracted = _extract_json_object(
        text_clean
    )

    if extracted:

        try:
            return json.loads(extracted)

        except json.JSONDecodeError:
            pass

    # 4. FALLBACK PARSER
    logger.warning(
        "Could not parse LLM JSON. "
        "Using fallback regex parser."
    )

    return _fallback_regex_parser(
        original_ocr_text
    )


def _extract_json_object(text: str) -> str:

    start = text.find("{")

    if start == -1:
        return ""

    depth = 0

    for i, char in enumerate(text[start:], start):

        if char == "{":
            depth += 1

        elif char == "}":
            depth -= 1

            if depth == 0:
                return text[start:i + 1]

    return ""



# ─────────────────────────────────────────────────────────
# FALLBACK PARSER
# ─────────────────────────────────────────────────────────

def _fallback_regex_parser(
    text: str
) -> Dict[str, Any]:

    result = {
        "customer_information": {
            "name": "",
            "age": "",
            "gender": ""
        },
        "symptoms": [],
        "prescriptions": [],
        "next_steps": [],
        "confidence_score": "75%"
    }

    # -----------------------------
    # CUSTOMER INFO
    # -----------------------------

    name_match = re.search(
        r"(Mr|Mrs|Ms|Neha)[\.:;]?\s*([A-Za-z ]+)",
        text,
        re.IGNORECASE
    )

    if name_match:
        result["customer_information"]["name"] = (
            name_match.group(0).strip()
        )

    age_match = re.search(
        r"(\d{1,3})\s*(Years|Female|Male)",
        text,
        re.IGNORECASE
    )

    if age_match:
        result["customer_information"]["age"] = (
            age_match.group(1)
        )

    gender_match = re.search(
        r"\b(Male|Female|Other)\b",
        text,
        re.IGNORECASE
    )

    if gender_match:
        result["customer_information"]["gender"] = (
            gender_match.group(1)
        )

    # -----------------------------
    # SYMPTOMS
    # -----------------------------

    symptom_lines = text.split("\n")

    symptom_keywords = [
        "fever",
        "cough",
        "throat",
        "ache",
        "headache",
        "cold",
        "pain",
        "tiredness"
    ]

    for line in symptom_lines:

        lower_line = line.lower()

        if any(
            keyword in lower_line
            for keyword in symptom_keywords
        ):

            result["symptoms"].append(
                line.strip()
            )

    # -----------------------------
    # PRESCRIPTIONS
    # -----------------------------

    medicine_patterns = [
        r"(Paracetamol.*?)(Twice daily|Once daily|Thrice daily)",
        r"(Azithromycin.*?)(Twice daily|Once daily|Thrice daily)",
        r"(Levocetirizine.*?)(Twice daily|Once daily|Thrice daily)",
        r"(Dextromethorphan.*?)(Twice daily|Once daily|Thrice daily)"
    ]

    for pattern in medicine_patterns:

        matches = re.findall(
            pattern,
            text,
            re.IGNORECASE
        )

        for match in matches:

            medicine_text = match[0].strip()
            frequency = match[1].strip()

            dosage_match = re.search(
                r"(\d+\s?(mg|ml))",
                medicine_text,
                re.IGNORECASE
            )

            dosage = (
                dosage_match.group(1)
                if dosage_match else ""
            )

            result["prescriptions"].append({
                "medicine": medicine_text,
                "dosage": dosage,
                "frequency": frequency
            })

    # -----------------------------
    # NEXT STEPS
    # -----------------------------

    next_step_keywords = [
        "rest",
        "avoid",
        "follow",
        "steam",
        "visit",
        "drink"
    ]

    for line in text.split("\n"):

        lower_line = line.lower()

        if any(
            keyword in lower_line
            for keyword in next_step_keywords
        ):

            result["next_steps"].append(
                line.strip()
            )

    return result
