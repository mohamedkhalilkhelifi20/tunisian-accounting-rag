---
title: Tunisian Accounting RAG - Inference Service
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Tunisian Accounting RAG — Inference Service

![Hugging Face](https://img.shields.io/badge/Hugging_Face-Spaces-FFD21E?logo=huggingface)
![Gradio](https://img.shields.io/badge/Interface-Gradio-orange)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch)
![ZeroGPU](https://img.shields.io/badge/Hardware-ZeroGPU-blue)

## 1. Overview

Ce service d'inférence constitue la couche de traitement neuronal du projet **Tunisian Accounting RAG**, un assistant intelligent spécialisé dans les normes comptables tunisiennes.

Il externalise deux opérations essentielles du pipeline RAG :

- La génération des embeddings des questions.
- Le reranking neuronal des passages documentaires récupérés.

Cette architecture permet à l'application Streamlit d'utiliser des modèles de grande taille sans nécessiter de GPU local.

### Project Links

- [GitHub — Main Repository](https://github.com/mohamedkhalilkhelifi20/tunisian-accounting-rag)
- [Hugging Face — Inference Space](https://huggingface.co/spaces/mohamed-khalil12/projet-comptaIA)

## 2. Architecture

```mermaid
flowchart LR
    APP["Streamlit RAG"]
    HF["Hugging Face Space"]
    EMB["Embedding 8B"]
    RR["Reranking 8B"]

    APP --> HF
    HF --> EMB
    HF --> RR
    EMB --> APP
    RR --> APP
```

Le service est indépendant de l'interface utilisateur, de la base vectorielle Qdrant et des fournisseurs de génération LLM.

## 3. Models

| Component | Model | Precision |
|---|---|---|
| Embedding | NVIDIA Nemotron-3.5-Embed-8B-BF16 | BF16 |
| Reranking | NVIDIA Nemotron-3.5-Rerank-8B-BF16 | BF16 |

### Embedding Model

- Dimension : 4096.
- Normalisation : L2.
- Préfixe des questions : `query: `.
- Compatibilité attendue avec la collection vectorielle du projet.

[Model documentation](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16)

### Reranking Model

- Évaluation de la pertinence des passages par rapport à la question.
- Classement selon les scores produits par le modèle.
- Sélection configurable des meilleurs passages.
- Top-K utilisé par l'application principale : 5.

[Model documentation](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16)

## 4. API Endpoints

### `/embed`

Transforme une question en représentation vectorielle normalisée.

**Input**

| Parameter | Type | Description |
|---|---|---|
| question | string | Question de l'utilisateur |

**Output**

| Field | Description |
|---|---|
| model | Identifiant du modèle |
| dimension | Dimension du vecteur |
| embedding | Vecteur de 4096 valeurs |

### `/rerank`

Classe les passages documentaires selon leur pertinence.

**Input**

| Parameter | Type | Description |
|---|---|---|
| question | string | Question de l'utilisateur |
| passages_json | string | Liste JSON des passages |
| top_k | integer | Nombre de passages à retourner |

**Output**

| Field | Description |
|---|---|
| model | Identifiant du modèle |
| total_passages | Nombre de passages reçus |
| rankings | Passages classés avec index, rang, score et texte |

## 5. Repository Structure

```text
huggingface_space/
├── app.py
├── requirements.txt
└── README.md
```

## 6. Technologies

- Python
- PyTorch
- Transformers
- Sentence Transformers
- Gradio
- Hugging Face Spaces
- ZeroGPU
- Accelerate

Les dépendances du service sont définies dans `requirements.txt`.

## 7. Deployment

Pour recréer le service :

1. Créer un nouveau Space sur Hugging Face.
2. Sélectionner le SDK Gradio.
3. Sélectionner le matériel ZeroGPU, sous réserve d'éligibilité et de disponibilité.
4. Ajouter `app.py`, `requirements.txt` et `README.md`.
5. Configurer les éventuels secrets dans les paramètres du Space.
6. Attendre la construction et le démarrage du service.
7. Vérifier les endpoints `/embed` et `/rerank`.

Les modèles sont chargés depuis Hugging Face Hub. Leurs poids ne sont pas inclus dans le dépôt GitHub.

## 8. Python Integration

Installer le client Gradio :

```bash
pip install gradio-client
```

### Generate an embedding

```python
import os
from gradio_client import Client

client = Client(
    "mohamed-khalil12/projet-comptaIA",
    token=os.getenv("HF_TOKEN")
)

result = client.predict(
    "Comment évaluer les stocks à la clôture ?",
    api_name="/embed"
)

print(result["dimension"])
```

### Rerank documents

```python
import json

passages = [
    "Les stocks sont évalués au coût.",
    "Les capitaux propres représentent les intérêts résiduels."
]

result = client.predict(
    "Comment évaluer les stocks ?",
    json.dumps(passages, ensure_ascii=False),
    1,
    api_name="/rerank"
)

print(result["rankings"])
```

Ces exemples illustrent l'intégration technique des endpoints et ne constituent pas des réponses comptables validées.

## 9. Integration with the RAG Pipeline

Dans l'application principale :

- `services/embedding_service.py` communique avec `/embed`.
- `services/qdrant_service.py` récupère les candidats documentaires.
- `services/reranking_service.py` communique avec `/rerank`.
- `services/context_builder.py` construit le contexte final.
- `services/rag_pipeline.py` orchestre l'ensemble du pipeline.

## 10. Experimental Configuration

Le service déployé utilise le reranker Nemotron 8B.

Les résultats expérimentaux définitifs des phases A5 et A8 reposent sur le reranker Nemotron 1B. Les performances mesurées avec ce dernier ne doivent pas être directement attribuées au service 8B.

La parité numérique entre les différents environnements d'embedding reste à établir.

## 11. Security and Limitations

- Ne jamais publier les tokens Hugging Face ou les clés API.
- Ne pas transmettre de données comptables confidentielles.
- Les quotas et la disponibilité GPU dépendent de Hugging Face.
- La latence peut varier selon la charge du service.
- Le fonctionnement gratuit et illimité n'est pas garanti.
- Le service réalise uniquement l'embedding et le reranking ; il ne génère pas de réponse comptable.

## 12. References

- [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces)
- [ZeroGPU Documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Gradio Documentation](https://www.gradio.app/docs)
- [Sentence Transformers](https://www.sbert.net/)
- [NVIDIA Models](https://huggingface.co/nvidia)

---

**Tunisian Accounting RAG — Neural Inference Service**

Academic project · Retrieval-Augmented Generation · Tunisian Accounting Standards
