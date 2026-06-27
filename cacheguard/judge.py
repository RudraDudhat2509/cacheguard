import os
import time

# Prompt + model chosen by an 8-config sweep (2 models x 4 prompt styles) on
# danger-band QQP pairs. 70B/cot won on the metric that matters for a SAFETY
# tool: trap-catching (block rate), at the best balanced accuracy (~71-74%).
_SYSTEM = (
    "You judge whether a cached answer can be safely reused for a NEW question.\n"
    "Say NO if any specific detail differs (region, time, quantity, entity, version).\n"
    "Examples:\n"
    "new:'refund policy for the US?' cached:'refund policy for Europe?' -> NO (different region)\n"
    "new:'how do i reset my password' cached:'how can i reset my password' -> YES (same intent)\n"
    "new:'distance to the moon' cached:'distance to the sun' -> NO (different object)\n"
    "new:'capital of France' cached:'what is the capital of France' -> YES (same question)\n"
    "Think in ONE short sentence, then on a new FINAL line write only YES or NO."
)


def _parse_verdict(text: str) -> bool:
    lines = [ln.strip() for ln in text.upper().splitlines() if ln.strip()]
    if not lines:
        return False
    return lines[-1].startswith("YES")

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class Judge:
    """Free/local answer-equivalence judge (Groq llama-3.3-70b by default).

    On any error it returns False (fail-safe): an unverified risky hit is
    treated as not-equivalent so the caller falls back to the real LLM. A weak
    judge therefore costs money, never correctness.
    """

    def __init__(self, client=None, model: str = DEFAULT_MODEL):
        if client is None:
            from groq import Groq

            client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self.client = client
        self.model = model

    def are_equivalent(self, query: str, cached_query: str, cached_answer: str) -> bool:
        prompt = (
            f"New question: {query}\n"
            f"Cached question: {cached_query}\n"
            f"Cached answer: {cached_answer}\n"
            "Reuse the cached answer for the new question?"
        )
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=60,
                )
                return _parse_verdict(resp.choices[0].message.content.strip())
            except Exception as e:
                if attempt < 3 and ("429" in str(e) or "rate" in str(e).lower()):
                    time.sleep(2 ** attempt)
                    continue
                return False  # fail-safe: real error -> treat as not-equivalent
        return False
