import gradio as gr
import spaces
import torch
import json

from sentence_transformers import SentenceTransformer, CrossEncoder


# ==================================================
# 1. Configuration
# ==================================================

EMBED_MODEL_ID = "nvidia/Nemotron-3.5-Embed-8B-BF16"

EMBED_REVISION = "a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894"

RERANK_MODEL_ID = "nvidia/Nemotron-3.5-Rerank-8B-BF16"

EMBED_DIMENSION = 4096


# ==================================================
# 2. Chargement du modèle Embedding
# ==================================================

embed_model = SentenceTransformer(
    EMBED_MODEL_ID,
    revision=EMBED_REVISION,
    trust_remote_code=False,
    device="cpu",
    model_kwargs={
        "torch_dtype": torch.bfloat16
    }
)

embed_model = embed_model.to("cuda")
embed_model.eval()


# ==================================================
# 3. Chargement du modèle Reranking
# ==================================================

rerank_model = CrossEncoder(
    RERANK_MODEL_ID,
    device="cpu",
    trust_remote_code=True,
    model_kwargs={
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa"
    }
)

rerank_model = rerank_model.to("cuda")


# ==================================================
# 4. API Embedding
# ==================================================

@spaces.GPU(duration=20)
def embed_query(question: str) -> dict:

    question = question.strip()

    if not question:
        raise gr.Error("Question vide.")

    vector = embed_model.encode(
        ["query: " + question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]

    if len(vector) != EMBED_DIMENSION:
        raise gr.Error("Dimension du vecteur incorrecte.")

    return {
        "model": EMBED_MODEL_ID,
        "dimension": len(vector),
        "embedding": vector.tolist()
    }


# ==================================================
# 5. API Reranking
# ==================================================

@spaces.GPU(duration=60)
def rerank_documents(
    question: str,
    passages_json: str,
    top_k: int = 5
) -> dict:

    question = question.strip()

    if not question:
        raise gr.Error("Question vide.")

    try:
        passages = json.loads(passages_json)

    except json.JSONDecodeError:
        raise gr.Error("JSON invalide.")

    if not isinstance(passages, list) or not passages:
        raise gr.Error("Une liste de passages est requise.")

    if not all(
        isinstance(p, str) and p.strip()
        for p in passages
    ):
        raise gr.Error("Les passages doivent être des textes non vides.")

    if top_k < 1:
        raise gr.Error("Top K doit être supérieur ou égal à 1.")

    top_k = min(top_k, len(passages))

    rankings = rerank_model.rank(
        question,
        passages,
        batch_size=4,
        top_k=top_k
    )

    return {
        "model": RERANK_MODEL_ID,
        "total_passages": len(passages),
        "rankings": [
            {
                "rank": rank,
                "index": int(result["corpus_id"]),
                "score": float(result["score"]),
                "text": passages[int(result["corpus_id"])]
            }
            for rank, result in enumerate(rankings, start=1)
        ]
    }


# ==================================================
# 6. Interface et API
# ==================================================

with gr.Blocks(title="ComptaIA - AI Services") as demo:

    gr.Markdown("# ComptaIA - AI Services")

    with gr.Tab("Embedding"):

        question_embed = gr.Textbox(label="Question")
        btn_embed = gr.Button("Embedding")
        output_embed = gr.JSON(label="Résultat")

        btn_embed.click(
            fn=embed_query,
            inputs=question_embed,
            outputs=output_embed,
            api_name="embed"
        )

    with gr.Tab("Reranking"):

        question_rerank = gr.Textbox(label="Question")
        passages = gr.Textbox(label="Passages JSON", lines=5)
        top_k = gr.Number(label="Top K", value=5, precision=0)

        btn_rerank = gr.Button("Reranking")
        output_rerank = gr.JSON(label="Résultat")

        btn_rerank.click(
            fn=rerank_documents,
            inputs=[question_rerank, passages, top_k],
            outputs=output_rerank,
            api_name="rerank"
        )

demo.queue(default_concurrency_limit=1).launch()