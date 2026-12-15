import os
import json
import time
from typing import List, Dict

# Load API key safely from environment variable (never hardcoded)
API_KEY = os.getenv("LLM_API_KEY", "")


class LLMChatClient:
    def __init__(self, system_instruction: str, max_history: int = 8, cost_per_1k_tokens: float = 0.0005):
        self.system_instruction = system_instruction
        self.max_history = max_history
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.history: List[Dict[str, str]] = []
        self.total_tokens = 0

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def build_messages(self, user_message: str) -> List[Dict[str, str]]:
        # Windowed history keeps token usage bounded
        trimmed = self.history[-self.max_history :]
        return [{"role": "system", "content": self.system_instruction}] + trimmed + [
            {"role": "user", "content": user_message}
        ]

    def chat(self, user_message: str, temperature: float = 0.4, max_tokens: int = 200, json_mode: bool = False) -> str:
        messages = self.build_messages(user_message)
        prompt_tokens = sum(self._estimate_tokens(m["content"]) for m in messages)

        for attempt in range(1, 3):
            try:
                if API_KEY:
                    import urllib.request
                    req_body = {
                        "model": "gpt-4o-mini",
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if json_mode:
                        req_body["response_format"] = {"type": "json_object"}
                    req = urllib.request.Request(
                        "https://api.openai.com/v1/chat/completions",
                        data=json.dumps(req_body).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
                    )
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        reply = data["choices"][0]["message"]["content"]
                else:
                    # Fallback simulation when LLM_API_KEY is not set in environment
                    if json_mode:
                        reply = json.dumps({"status": "success", "turns": len(messages), "response": f"Handled: {user_message}"})
                    else:
                        reply = f"[Simulated LLM Reply | temp={temperature}] Processed '{user_message}' with {len(messages)} context messages."

                completion_tokens = self._estimate_tokens(reply)
                self.total_tokens += prompt_tokens + completion_tokens
                self.history.append({"role": "user", "content": user_message})
                self.history.append({"role": "assistant", "content": reply})
                return reply
            except Exception as exc:
                if attempt == 2:
                    return json.dumps({"error": str(exc), "status": "failed"})
                time.sleep(1)
        return ""

    def usage_report(self) -> Dict[str, float]:
        est_cost = round((self.total_tokens / 1000) * self.cost_per_1k_tokens, 6)
        return {"total_tokens": self.total_tokens, "estimated_cost_usd": est_cost}


if __name__ == "__main__":
    bot = LLMChatClient(system_instruction="You are a concise Python engineering mentor.")
    print("Turn 1:", bot.chat("How should I store LLM API keys safely?"))
    print("Turn 2 (JSON):", bot.chat("Summarize that rule in JSON.", json_mode=True))
    print("Usage Report:", bot.usage_report())
