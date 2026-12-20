import json
import math
import re
from pathlib import Path

MAX_CONTEXT_TOKENS = 8192
CONTEXT_MODE = "structured"
COUNTER_ID = "unicode_word_punctuation_proxy"

BASE_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" / "rag_system.txt"


def load_system_prompt():

    if not SYSTEM_PROMPT_PATH.is_file():
        raise FileNotFoundError(
            f"Prompt introuvable : {SYSTEM_PROMPT_PATH}"
        )

    prompt = SYSTEM_PROMPT_PATH.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not prompt:
        raise ValueError("Le prompt système est vide")

    return prompt


def count_tokens(text):
    return len(
        re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    )


def render_context(context):
    return json.dumps(
        context["passages"],
        ensure_ascii=False,
        separators=(",", ":")
    )


def build_prompt(question, context):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question vide")

    return {
        "instructions": load_system_prompt(),
        "question": question.strip(),
        "context": render_context(context)
    }

def build_context(
    passages,
    corpus,
    max_context_tokens,
    token_counter,
    *,
    mode="structured",
    counter_id="unspecified"
):

    if mode not in ("baseline", "structured", "enriched"):
        raise ValueError("Mode inconnu")

    if type(max_context_tokens) is not int or max_context_tokens < 1:
        raise ValueError("Budget invalide")

    items = []
    seen = set()
    excluded = []
    previous = 0

    def make(cid, rank, score, trigger=None):

        c = corpus[cid]
        m = c["metadata"]

        p = {
            "chunk_id": cid,
            "text": c["text"]
        }

        if mode != "baseline":
            p.update(
                document_id=m["document_id"],
                source=m["source"],
                pages=m["pages"],
                type=c["type"],
                titles=[
                    t["text"]
                    for t in m.get("context_titles", [])
                ],
                table_part_id=m.get("table_part_id")
            )

        p.update(
            origin=(
                "retrieval"
                if trigger is None
                else "table_continuation"
            ),
            rank=rank,
            score=score,
            triggered_by=trigger
        )

        return p

    for r in passages:

        cid = r["chunk_id"]
        rank = r["rank"]
        score = r["score"]

        if (
            type(rank) is not int
            or rank <= previous
            or not math.isfinite(score)
        ):
            raise ValueError("Rang ou score invalide")

        previous = rank

        if cid not in corpus:
            raise ValueError("Chunk inconnu")

        if cid in seen:
            excluded.append({
                "chunk_id": cid,
                "reason": "duplicate_id"
            })
            continue

        seen.add(cid)
        items.append(make(cid, rank, score))

    groups = []

    if mode == "enriched":

        for p in list(items):

            cid = p["chunk_id"]
            c = corpus[cid]
            m = c["metadata"]
            related = m.get("related_chunk_ids", [])

            if c["type"] != "table" or not related:
                continue

            group = {cid, *related}

            for rid in related:

                rc = corpus[rid]
                rm = rc["metadata"]

                if (
                    rc["type"] != "table"
                    or rm["document_id"] != m["document_id"]
                    or rm.get("table_group") != m.get("table_group")
                    or set(rm.get("related_chunk_ids", []))
                    != group - {rid}
                ):
                    raise ValueError("Continuation incohérente")

                if rid not in seen:
                    items.append(make(rid, None, None, cid))
                    seen.add(rid)

            if group not in groups:
                groups.append(group)

    def count():

        for i, p in enumerate(items, 1):
            p["ref"] = f"[{i}]"

        return token_counter(
            render_context({"passages": items})
        )

    while count() > max_context_tokens:

        if not items:
            raise ValueError(
                "Budget inférieur au contexte vide"
            )

        cid = items[-1]["chunk_id"]

        remove = next(
            (g for g in groups if cid in g),
            {cid}
        )

        excluded.extend(
            {
                "chunk_id": p["chunk_id"],
                "reason": "budget"
            }
            for p in items
            if p["chunk_id"] in remove
        )

        items[:] = [
            p for p in items
            if p["chunk_id"] not in remove
        ]

    return {
        "passages": items,
        "excluded": excluded,
        "mode": mode,
        "context_tokens": count(),
        "counter_id": counter_id,
        "max_context_tokens": max_context_tokens
    }


# Adaptateur pour notre application Streamlit

def prepare_context(chunks):

    corpus = {}
    passages = []

    for rank, chunk in enumerate(chunks, start=1):

        payload = chunk["payload"]
        chunk_id = payload["chunk_id"]

        corpus[chunk_id] = payload

        passages.append({
            "chunk_id": chunk_id,
            "rank": rank,
            "score": float(chunk["rerank_score"])
        })

    return build_context(
        passages=passages,
        corpus=corpus,
        max_context_tokens=MAX_CONTEXT_TOKENS,
        token_counter=count_tokens,
        mode=CONTEXT_MODE,
        counter_id=COUNTER_ID
    )