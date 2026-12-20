import streamlit as st

from config import APP_NAME
from ui.sidebar import render_sidebar
from ui.welcome import render_welcome
from ui.chatbot import render_chatbot
from services.rag_pipeline import run_rag


st.set_page_config(
    page_title=APP_NAME,
    page_icon="📚",
    layout="wide"
)


# Gestion des erreurs techniques
def get_error_message(error):

    details = (
        str(error) + " " + str(error.__cause__)
    ).lower()

    if any(word in details for word in (
        "quota",
        "429",
        "rate limit",
        "runs limit"
    )):
        return (
            "Le quota du service utilisé est atteint. "
            "Veuillez réessayer ultérieurement."
        )

    if any(word in details for word in (
        "401",
        "403",
        "unauthorized",
        "invalid token",
        "authentication"
    )):
        return (
            "Erreur d'authentification. "
            "Veuillez vérifier la configuration des API."
        )

    if any(word in details for word in (
        "timeout",
        "timed out"
    )):
        return (
            "Le service met trop de temps à répondre. "
            "Veuillez réessayer ultérieurement."
        )

    if any(word in details for word in (
        "503",
        "502",
        "unavailable",
        "degraded"
    )):
        return (
            "Un service du pipeline RAG est "
            "temporairement indisponible."
        )

    return (
        "Une erreur technique est survenue pendant "
        "le traitement de votre question."
    )


# Initialisation de l'historique
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
provider, model_id, diagnostic = render_sidebar()


# Page d'accueil
suggestion = None

if not st.session_state.messages:
    suggestion = render_welcome()


# Affichage de la conversation
render_chatbot(
    st.session_state.messages,
    diagnostic
)


# Question utilisateur
question = st.chat_input(
    "Posez votre question comptable..."
) or suggestion


if question and question.strip():

    question = question.strip()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner(
        "Recherche et analyse des normes comptables..."
    ):

        try:

            result = run_rag(
                question=question,
                provider=provider,
                model_id=model_id
            )

            st.session_state.messages.append({
                "role": "assistant",
                **result
            })

        except Exception as error:

            print(
                f"Erreur RAG : {type(error).__name__}"
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": get_error_message(error),
                "sources": [],
                "chunks": [],
                "abstention": False,
                "status": "technical_error",
                "model": f"{provider} — {model_id}"
            })

    st.rerun()