import streamlit as st


def render_welcome():

    st.markdown("""
        <div style="text-align:center; padding-top:80px;">
            <h1>Bienvenue sur NIXAM RAG</h1>
            <h3>Comment puis-je vous aider ?</h3>
            <p>Votre assistant des normes comptables tunisiennes.</p>
        </div>
    """, unsafe_allow_html=True)

    st.write("")

    col1, col2 = st.columns(2)

    suggestions = [
        "Comment évaluer les stocks ?",
        "Quels sont les éléments des capitaux propres ?",
        "Comment comptabiliser les revenus ?",
        "Comment évaluer les immobilisations corporelles ?"
    ]

    for i, question in enumerate(suggestions):
        with col1 if i % 2 == 0 else col2:
            if st.button(question, use_container_width=True):
                return question

    return None