APP_NAME = "PROJET RAG"

APP_DESCRIPTION = "Assistant des normes comptables tunisiennes"

MODELS = {
    "GroqCloud": {
        "Qwen 3.8 27B": "qwen/qwen3.8-27b",
        "GPT-OSS 120B": "openai/gpt-oss-120b",
        "GPT-OSS 20B": "openai/gpt-oss-20b"
    },
    "OpenRouter": {
        "GLM 5.3": "z-ai/glm-5.3:free",
        "NVIDIA Nemotron Super VL": "nvidia/nemotron-3.5-super-vl:free"
    },
    "NVIDIA API": {
        "Nemotron Ultra": "nvidia/nemotron-3-ultra-550b-a55b"
    },
    "Google Gemini": {
        "Gemini Hydrogen": "gemini-4-hydrogen",
        "Gemini Flash": "gemini-3.8-flash"
    },
    "Ollama": {
        "Qwen 3.8 27B": "nixam-qwen"
    }
}

PROVIDERS = list(MODELS.keys())

TOP_K = 5

CORPUS = {
    "NC01": "Norme comptable générale",
    "NC02": "Capitaux propres",
    "NC03": "Revenus",
    "NC04": "Stocks",
    "NC05": "Immobilisations corporelles"
}