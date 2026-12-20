import json
import re

from services.embedding_service import embed_query
from services.qdrant_service import retrieve_chunks
from services.reranking_service import rerank_chunks
from services.context_builder import (
    prepare_context,
    build_prompt
)
from services.llm_service import generate_response


TOP_K_RETRIEVAL = 100
TOP_K_RERANK = 5

ABSTENTION_MESSAGE = (
    "Les passages documentaires disponibles ne "
    "contiennent pas suffisamment d'informations "
    "pour répondre à cette question."
)

RESPONSE_CONTRACT = """
FORMAT TECHNIQUE OBLIGATOIRE

Retourne uniquement un objet JSON valide,
sans bloc Markdown autour du JSON.

Structure :

{
    "status": "answer",
    "response": "Réponse destinée à l'utilisateur"
}

Valeurs autorisées pour status :

- answer : réponse suffisamment documentée.
- partial : réponse partiellement documentée.
- abstain : preuves documentaires insuffisantes.
- out_of_scope : question hors périmètre.
- clarify : précision nécessaire.

Pour answer et partial :
- La réponse doit contenir des citations [n].
- Utilise uniquement les références disponibles.
- Ne réponds pas aux parties non documentées.

Pour abstain et out_of_scope :
- Ne fournis aucune réponse normative.

Pour clarify :
- Pose uniquement la question de clarification.

Le champ response peut contenir du Markdown,
des tableaux et des citations.
"""


def parse_response(raw_answer):

    if not isinstance(raw_answer, str):
        raise ValueError("Réponse LLM invalide.")

    raw_answer = raw_answer.strip()

    # Accepter un éventuel bloc JSON Markdown
    raw_answer = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw_answer,
        flags=re.IGNORECASE
    )

    raw_answer = re.sub(
        r"\s*```$",
        "",
        raw_answer
    )

    data = json.loads(raw_answer)

    if not isinstance(data, dict):
        raise ValueError("Format JSON incorrect.")

    status = data.get("status")
    response = data.get("response")

    allowed_status = {
        "answer",
        "partial",
        "abstain",
        "out_of_scope",
        "clarify"
    }

    if status not in allowed_status:
        raise ValueError("Statut de réponse invalide.")

    if not isinstance(response, str):
        raise ValueError("Contenu de réponse invalide.")

    if not response.strip():
        raise ValueError("Réponse vide.")

    return status, response.strip()


def run_rag(
    question: str,
    provider: str,
    model_id: str
) -> dict:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question est vide.")

    question = question.strip()

    # 1. Embedding
    query_vector = embed_query(question)

    # 2. Retrieval
    candidates = retrieve_chunks(
        query_vector,
        top_k=TOP_K_RETRIEVAL
    )

    # 3. Reranking
    ranked_chunks = rerank_chunks(
        question,
        candidates,
        top_k=TOP_K_RERANK
    )

    # 4. Context Augmentation
    context = prepare_context(ranked_chunks)

    passages = context["passages"]

    # Structure commune des résultats
    result = {
        "content": "",
        "sources": [],
        "chunks": passages,
        "abstention": False,
        "status": None,
        "validation_error": None,
        "model": f"{provider} — {model_id}",
        "retrieved_count": len(candidates),
        "reranked_count": len(ranked_chunks),
        "context_tokens": context["context_tokens"]
    }

    def abstain(
        message=ABSTENTION_MESSAGE,
        status="abstain",
        validation_error=None
    ):

        return {
            **result,
            "content": message,
            "sources": [],
            "abstention": True,
            "status": status,
            "validation_error": validation_error
        }

    # Aucun contexte disponible
    if not passages:
        return abstain()

    prompt = build_prompt(question, context)

    messages = [
        {
            "role": "system",
            "content": (
                prompt["instructions"]
                + "\n\n"
                + RESPONSE_CONTRACT
            )
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": prompt["question"],
                    "contexte_documentaire": passages
                },
                ensure_ascii=False
            )
        }
    ]

    # 5. Answer Generation
    raw_answer = generate_response(
        provider=provider,
        model_id=model_id,
        messages=messages,
        temperature=0,
        max_tokens=4096
    )

    # 6. Validation du format
    try:
        status, answer = parse_response(raw_answer)

    except (ValueError, TypeError) as error:

        return abstain(
            message=(
                "La réponse générée n'a pas pu être "
                "validée. Aucune réponse comptable "
                "non vérifiée ne sera affichée."
            ),
            status="validation_failed",
            validation_error=str(error)
        )

    # 7. Gestion des comportements
    if status == "abstain":
        return abstain()

    if status == "out_of_scope":

        return abstain(
            message=(
                "Cette question dépasse le périmètre "
                "documentaire de cet assistant."
            ),
            status="out_of_scope"
        )

    # 8. Vérification des citations
    valid_refs = {
        p["ref"] for p in passages
    }

    cited_refs = set(
        re.findall(r"\[\d+\]", answer)
    )

    invalid_refs = cited_refs - valid_refs

    if invalid_refs:

        return abstain(
            message=(
                "La réponse générée contient des "
                "références documentaires invalides."
            ),
            status="validation_failed",
            validation_error=(
                f"Citations invalides : "
                f"{sorted(invalid_refs)}"
            )
        )

    # Clarification sans réponse normative
    if status == "clarify":

        return {
            **result,
            "content": answer,
            "status": "clarify"
        }

    # Réponse documentaire sans citation
    if not cited_refs:

        return abstain(
            message=(
                "La réponse générée ne contient "
                "aucune référence documentaire valide."
            ),
            status="validation_failed",
            validation_error="Citations absentes"
        )

    # 9. Sources réellement citées
    sources = [
        {
            "reference": p["ref"],
            "document": p["document_id"],
            "source": p["source"],
            "pages": p["pages"],
            "chunk_id": p["chunk_id"]
        }
        for p in passages
        if p["ref"] in cited_refs
    ]

    # 10. Résultat final
    return {
        **result,
        "content": answer,
        "sources": sources,
        "status": status
    }