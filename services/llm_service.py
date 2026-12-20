import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


API_CONFIG = {
    "GroqCloud": {
        "base_url": "https://api.groq.com/openai/v1",
        "key": "GROQ_API_KEY"
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key": "OPENROUTER_API_KEY"
    },
    "NVIDIA API": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key": "NVIDIA_API_KEY"
    },
    "Google Gemini": {
        "base_url": (
            "https://generativelanguage.googleapis.com"
            "/v1beta/openai/"
        ),
        "key": "GEMINI_API_KEY"
    }
}


def get_client(provider):

    if provider == "Ollama":
        return OpenAI(
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434"
            ).rstrip("/") + "/v1",
            api_key="ollama",
            timeout=180,
            max_retries=0
        )

    if provider not in API_CONFIG:
        raise ValueError("Fournisseur non supporté.")

    config = API_CONFIG[provider]

    api_key = os.getenv(config["key"])

    if not api_key:
        raise ValueError(
            f"Clé API manquante : {config['key']}"
        )

    return OpenAI(
        base_url=config["base_url"],
        api_key=api_key,
        timeout=120,
        max_retries=0
    )


def generate_response(
    provider,
    model_id,
    messages,
    temperature=0,
    max_tokens=4096
):

    client = get_client(provider)

    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("Réponse vide du modèle.")

    return content