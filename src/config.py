# Model names as they appear in Ollama (run "ollama list" to see yours).
# If a name is not available, pick another size from ollama.com/library
# and change it here. Nothing else needs to change.
TIERS = {
    "small": "qwen2.5:0.5b",
    "medium": "qwen2.5:3b",
    "strong": "qwen2.5:7b",
}

# SIMULATED reference prices in dollars per 1 million tokens.
# Local models are free, so these are only to compare cost fairly.
PRICE_PER_1M_TOKENS = {
    "small": 0.05,
    "medium": 0.30,
    "strong": 1.50,
}
