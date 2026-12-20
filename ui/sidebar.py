import streamlit as st

from config import APP_NAME, PROVIDERS, MODELS, CORPUS


def render_sidebar():

    with st.sidebar:

        st.title(APP_NAME)

        if st.button(
            "＋ Nouvelle discussion",
            use_container_width=True
        ):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        st.subheader("Configuration")

        provider = st.selectbox(
            "Fournisseur",
            PROVIDERS
        )

        model_name = st.selectbox(
            "Modèle",
            list(MODELS[provider].keys()),
            key=f"model_{provider}"
        )

        model_id = MODELS[provider][model_name]

        if provider == "Ollama":
            st.caption("Exécution locale")
        else:
            st.caption("Exécution via API")

        diagnostic = st.toggle("Mode diagnostic")

        st.divider()

        st.subheader("Corpus documentaire")

        for code, name in CORPUS.items():
            st.caption(f"📄 {code} — {name}")

    return provider, model_id, diagnostic