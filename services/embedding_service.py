import os
import math

from dotenv import load_dotenv
from gradio_client import Client

load_dotenv()

HF_SPACE_ID = os.getenv("HF_SPACE_ID")
HF_TOKEN = os.getenv("HF_TOKEN")

EMBEDDING_MODEL = "nvidia/Nemotron-3.5-Embed-8B-BF16"
EMBEDDING_DIMENSION = 4096


def embed_query(question: str) -> list[float]:

    question = question.strip()

    if not question:
        raise ValueError("La question est vide.")

    if not HF_SPACE_ID:
        raise RuntimeError("HF_SPACE_ID non configuré.")

    try:
        client = Client(
            HF_SPACE_ID,
            token=HF_TOKEN
        )

        result = client.predict(
            question,
            api_name="/embed"
        )

    except Exception as e:
        raise RuntimeError(
            f"Erreur API Embedding Hugging Face : {e}"
        ) from e

    if result.get("model") != EMBEDDING_MODEL:
        raise RuntimeError("Modèle Embedding incorrect.")

    vector = result.get("embedding")

    if not isinstance(vector, list):
        raise RuntimeError("Vecteur Embedding invalide.")

    if len(vector) != EMBEDDING_DIMENSION:
        raise RuntimeError("Dimension Embedding incorrecte.")

    vector = [float(x) for x in vector]

    if not all(math.isfinite(x) for x in vector):
        raise RuntimeError("Vecteur contenant des valeurs invalides.")

    # Normalisation L2 finale
    norm = math.sqrt(sum(x * x for x in vector))

    if norm == 0:
        raise RuntimeError("Vecteur Embedding nul.")

    return [x / norm for x in vector]