import streamlit as st


STATUS_LABELS = {
    "answer": "Réponse documentée",
    "partial": "Réponse partiellement documentée",
    "abstain": "Informations insuffisantes",
    "out_of_scope": "Question hors périmètre",
    "clarify": "Précision nécessaire",
    "validation_failed": "Échec de validation"
}


def format_pages(pages):

    if not pages:
        return "Non disponibles"

    if isinstance(pages, (list, tuple)):
        return ", ".join(str(page) for page in pages)

    return str(pages)


def render_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Sources documentaires ({len(sources)})"
    ):

        for index, source in enumerate(sources):

            if index > 0:
                st.divider()

            reference = source.get("reference", "")
            document = source.get("document", "")
            filename = source.get("source", "")
            pages = format_pages(source.get("pages"))

            st.markdown(f"**{reference} — {document}**")

            st.write(f"Document : {filename}")
            st.write(f"Pages : {pages}")

            if source.get("chunk_id"):
                st.caption(
                    f"Identifiant : {source['chunk_id']}"
                )


def render_diagnostic(message):

    chunks = message.get("chunks", [])

    with st.expander(
        f"Mode diagnostic — {len(chunks)} passages"
    ):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Candidats",
            message.get("retrieved_count", "—")
        )

        col2.metric(
            "Reranking",
            message.get("reranked_count", "—")
        )

        col3.metric(
            "Contexte (proxy)",
            message.get("context_tokens", "—")
        )

        if message.get("status"):
            status = message["status"]

            st.caption(
                f"Statut : "
                f"{STATUS_LABELS.get(status, status)}"
            )

        if message.get("validation_error"):
            st.error(message["validation_error"])

        if not chunks:
            st.info("Aucun passage documentaire disponible.")
            return

        st.markdown("#### Passages transmis au LLM")

        for index, chunk in enumerate(chunks):

            st.divider()

            reference = chunk.get(
                "ref",
                f"[{index + 1}]"
            )

            document = chunk.get(
                "document_id",
                "Non disponible"
            )

            st.markdown(
                f"**{reference} — {document}**"
            )

            st.write(
                f"Source : "
                f"{chunk.get('source', 'Non disponible')}"
            )

            st.write(
                f"Pages : "
                f"{format_pages(chunk.get('pages'))}"
            )

            st.write(
                f"Rang : "
                f"{chunk.get('rank', '—')}"
            )

            score = chunk.get("score")

            if isinstance(score, (int, float)):
                st.write(
                    f"Score de reranking : {score:.4f}"
                )

            st.caption(
                f"Type : {chunk.get('type', '—')}"
            )

            st.caption(
                f"Identifiant : "
                f"{chunk.get('chunk_id', '—')}"
            )

            titles = chunk.get("titles", [])

            if titles:
                st.caption(
                    "Section : " + " > ".join(titles)
                )

            st.markdown("**Contenu documentaire**")

            st.text(chunk.get("text", ""))

        st.divider()

        st.markdown("#### Métadonnées techniques")

        st.json(chunks, expanded=False)


def render_status(message):

    status = message.get("status")

    if status == "partial":

        st.warning(
            "Certaines parties de la question ne sont "
            "pas suffisamment documentées."
        )

    elif status == "validation_failed":

        st.error(
            "La réponse n'a pas satisfait les "
            "contrôles de validation."
        )

    elif status == "clarify":

        st.caption("Une précision est nécessaire.")

    elif status == "out_of_scope":

        st.caption("Question hors périmètre documentaire.")

    elif (
        status == "abstain"
        or message.get("abstention", False)
    ):

        st.caption("Abstention documentaire.")


def render_chatbot(messages, diagnostic):

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] != "assistant":
                continue

            render_status(message)

            render_sources(
                message.get("sources", [])
            )

            if diagnostic:
                render_diagnostic(message)

            if message.get("model"):
                st.caption(
                    f"Modèle : {message['model']}"
                )