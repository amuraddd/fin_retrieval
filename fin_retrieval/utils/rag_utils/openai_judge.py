"""Call GPT-4o for reference-based answer evaluation."""

import json
import os
import ssl
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi


JUDGE_MODEL = "gpt-4o"


def judge_answer(rubric: str, answer_data: str) -> str:
    """Send the rubric and answer data in separate API messages and return the verdict.

    The request uses OPENAI_API_KEY and a short completion budget for the
    binary verdict. Missing credentials or API failures raise RuntimeError.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY to score answer correctness with GPT-4o.")

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": rubric},
            {"role": "user", "content": answer_data},
        ],
        "temperature": 0,
        "max_completion_tokens": 16,
        "store": False,
    }
    request = Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        tls_context = ssl.create_default_context()
        tls_context.load_verify_locations(cafile=certifi.where())
        with urlopen(request, timeout=30, context=tls_context) as response:
            verdict = json.load(response)["choices"][0]["message"]["content"]
    except HTTPError as exc:
        raise RuntimeError(f"GPT-4o judge request failed with HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        raise RuntimeError(f"Could not reach the GPT-4o judge API: {reason}") from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("GPT-4o judge API returned an unexpected response.") from exc
    return verdict or ""
