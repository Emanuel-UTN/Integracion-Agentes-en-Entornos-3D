# Cliente HTTP para kev-0.8b (/v1/systemone) + conteo de tokens

import json
import time
from typing import Dict, Tuple
import requests

from config import KEV_MODEL, KEV_TIMEOUT_SECONDS, KEV_URL


def estimate_tokens(state_str: str, questions_obj: dict) -> int:
    raw = f"{state_str} {json.dumps(questions_obj, ensure_ascii=False)}"
    opts_count = sum(len(q.get("criteria", {})) for q in questions_obj.values())
    return int(len(raw) / 3.8) + 4 + (opts_count * 2)


class KevClient:
    """Cliente ligero para el motor System 1 (kev-0.8b) sobre /v1/systemone."""

    def __init__(self, url: str = KEV_URL, model: str = KEV_MODEL, timeout: float = KEV_TIMEOUT_SECONDS):
        self.url = url
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    def predict(self, state_dict: dict, questions: dict) -> Tuple[Dict, int, float]:
        t0 = time.perf_counter()
        state_str = json.dumps(state_dict, ensure_ascii=False)
        tokens_used = estimate_tokens(state_str, questions)
        payload = {
            "state": state_str,
            "model": self.model,
            "questions": questions,
        }

        resp = self.session.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        usage = data.get("usage", {})
        if isinstance(usage, dict) and "input_tokens" in usage:
            tokens_used = int(usage["input_tokens"])

        elapsed = time.perf_counter() - t0
        return data.get("answers", {}), tokens_used, elapsed