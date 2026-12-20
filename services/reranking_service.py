import os
import json
import math

from dotenv import load_dotenv
from gradio_client import Client

load_dotenv()

HF_SPACE_ID = os.getenv("HF_SPACE_ID")
HF_TOKEN = os.getenv("HF_TOKEN")

RERANK_MODEL = "nvidia/Nemotron-3.5-Rerank-8B-BF16"


def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = 5
) -> list[dict]:

    question = question.strip()

    if not question:
        raise ValueError("La question est vide.")

    if not chunks:
        return []

    if top_k < 1:
        raise ValueError("Top K invalide.")

    if not HF_SPACE_ID:
        raise RuntimeError("HF_SPACE_ID non configuré.")

    passages = [
        chunk["payload"]["text"]
        for chunk in chunks
    ]

    top_k = min(top_k, len(passages))

    try:
        client = Client(
            HF_SPACE_ID,
            token=HF_TOKEN
        )

        result = client.predict(
            question,
            json.dumps(passages, ensure_ascii=False),
            top_k,
            api_name="/rerank"
        )

    except Exception as e:
        raise RuntimeError(
            f"Erreur API Reranking Hugging Face : {e}"
        ) from e

    if result.get("model") != RERANK_MODEL:
        raise RuntimeError("Modèle Reranking incorrect.")

    rankings = result.get("rankings")

    if not isinstance(rankings, list):
        raise RuntimeError("Résultats Reranking invalides.")

    if len(rankings) != top_k:
        raise RuntimeError("Nombre de résultats incorrect.")

    reranked_chunks = []
    seen_indices = set()

    for item in rankings:

        index = int(item["index"])
        score = float(item["score"])

        if not 0 <= index < len(chunks):
            raise RuntimeError("Index Reranking invalide.")

        if index in seen_indices:
            raise RuntimeError("Index Reranking dupliqué.")

        if not math.isfinite(score):
            raise RuntimeError("Score Reranking invalide.")

        seen_indices.add(index)

        chunk = chunks[index].copy()
        chunk["rerank_score"] = score

        reranked_chunks.append(chunk)

    reranked_chunks.sort(
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )

    return reranked_chunks