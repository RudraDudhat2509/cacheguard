import os

_SYSTEM = (
    "You decide if a cached answer correctly answers a new question. "
    "Reply with exactly YES or NO. "
    "YES only if the cached answer is fully correct for the new question."
)


class Judge:
    """Free/local answer-equivalence judge (Groq llama-3.1-8b by default).

    On any error it returns False (fail-safe): an unverified risky hit is
    treated as not-equivalent so the caller falls back to the real LLM. A weak
    judge therefore costs money, never correctness.
    """

    def __init__(self, client=None):
        if client is None:
            from groq import Groq

            client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self.client = client

    def are_equivalent(self, query: str, cached_query: str, cached_answer: str) -> bool:
        prompt = (
            f"New question: {query}\n"
            f"Cached question: {cached_query}\n"
            f"Cached answer: {cached_answer}\n"
            "Does the cached answer correctly answer the new question? YES or NO."
        )
        try:
            resp = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip().upper().startswith("YES")
        except Exception:
            return False
