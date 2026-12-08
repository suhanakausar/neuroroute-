import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"


def ask(model_name, prompt, timeout=120):
    """Send a prompt to a local Ollama model and return the answer plus stats."""
    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()

    latency = time.time() - start
    tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)

    return {
        "model": model_name,
        "answer": data.get("response", "").strip(),
        "latency": round(latency, 3),
        "tokens": tokens,
    }


if __name__ == "__main__":
    # Quick test: run this file directly to try it.
    result = ask("qwen2.5:0.5b", "What is 2+2? Answer in one word.")
    print(result)
