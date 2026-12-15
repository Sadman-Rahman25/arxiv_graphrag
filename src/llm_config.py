"""Central Groq model settings for every LLM call in this project.

Groq shut down `llama-3.3-70b-versatile` on 16 Aug 2026, after which every
generation / judge / extraction call failed with "model_decommissioned".
`openai/gpt-oss-120b` is Groq's recommended replacement.

Override in .env (or HF Space secrets) without touching code:
    GROQ_MODEL=openai/gpt-oss-120b
    GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
    GROQ_REASONING_EFFORT=low        # low | medium | high
"""
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL") or "openai/gpt-oss-20b"
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT") or "low"

# gpt-oss spends part of its token budget on hidden reasoning before the
# answer, so old Llama-sized max_tokens limits can cut the JSON off.
REASONING_TOKEN_HEADROOM = 1024

_UNAVAILABLE_MARKERS = ("decommissioned", "model_not_found", "does not exist",
                        "not supported")


def model_params(model):
    """Extra request params for reasoning models (gpt-oss on Groq)."""
    if str(model).startswith("openai/gpt-oss"):
        return {"extra_body": {"reasoning_effort": REASONING_EFFORT,
                               "include_reasoning": False}}
    return {}


def chat_json(client, model, messages, temperature=0.0, max_tokens=1500):
    """JSON-mode chat completion that adapts to reasoning models and falls
    back to FALLBACK_MODEL if Groq reports `model` as retired or unknown.

    Returns the raw completion object (callers read .choices[0].message.content).
    """
    models = [model]
    if FALLBACK_MODEL and FALLBACK_MODEL != model:
        models.append(FALLBACK_MODEL)
    last_error = None
    for m in models:
        params = model_params(m)
        tokens = max_tokens + (REASONING_TOKEN_HEADROOM if params else 0)
        try:
            return client.chat.completions.create(
                model=m,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=tokens,
                **params,
            )
        except Exception as e:
            if any(k in str(e).lower() for k in _UNAVAILABLE_MARKERS):
                print(f"  [llm] model {m!r} unavailable: {e}")
                last_error = e
                continue
            raise
    raise RuntimeError(f"No usable Groq model (tried {models}): {last_error}")
