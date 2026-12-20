# Tunisian Accounting RAG

**Assistant intelligent des normes comptables tunisiennes — Retrieval-Augmented Generation**

![Python](https://img.shields.io/badge/Python-3.13-blue) ![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red) ![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-purple) ![RAG](https://img.shields.io/badge/Architecture-RAG-green)

| Corpus | Pages physiques | Chunks | Notebooks | Réponses évaluées A7 + A8 |
|---:|---:|---:|---:|---:|
| 5 normes | 100 | 300 | 14 | 963 |

## Sommaire

- [Présentation](#1-présentation) · [Fonctionnalités](#2-objectifs-et-fonctionnalités) · [Architecture](#3-architecture)
- [Corpus](#4-corpus-documentaire) · [Dépôt](#5-organisation-du-dépôt) · [Pipeline expérimental](#6-pipeline-expérimental)
- [Technologies](#7-technologies-et-configuration) · [Installation](#8-installation-et-lancement) · [Modèles](#9-modèles-de-génération-configurés)
- [Utilisation](#10-exemples-dutilisation) · [Résultats](#11-résultats-expérimentaux) · [Reproductibilité](#12-reproductibilité-des-expériences)
- [Sécurité](#13-sécurité-et-limites) · [Perspectives](#14-perspectives) · [Références](#15-références-techniques)
- [![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://tunisian-accounting-rag.streamlit.app/)

## 1. Présentation

Ce mini-projet académique développe un assistant conversationnel spécialisé dans les normes comptables tunisiennes. Il combine la recherche documentaire sémantique et la génération de réponses par des modèles de langage (LLM). Contrairement à un chatbot reposant uniquement sur les connaissances internes d'un LLM, il récupère des passages pertinents du corpus avant de produire une réponse accompagnée de références documentaires.

Le projet constitue une brique expérimentale du futur système Nixam. Son périmètre actuel est limité aux cinq normes comptables du corpus : il ne constitue ni un logiciel de tenue comptable, ni un moteur fiscal actualisé, ni un substitut à un expert-comptable.

## 2. Objectifs et fonctionnalités

- Interroger les normes en langage naturel, notamment en français.
- Retrouver les passages pertinents grâce aux embeddings et à Qdrant.
- Affiner la sélection documentaire par reranking neuronal.
- Construire un contexte structuré et générer des réponses sourcées.
- Afficher les références, documents et pages disponibles.
- Inspecter les passages transmis au LLM dans le mode diagnostic.
- Signaler les informations insuffisantes et contrôler les références produites.
- Conserver l'historique des échanges pendant la session Streamlit.
- Sélectionner un fournisseur et un modèle de génération parmi les configurations disponibles.

L'historique affiché ne constitue pas une mémoire conversationnelle persistante et n'est pas automatiquement injecté dans le contexte du LLM.

## Live Demo

L'application est accessible publiquement via Streamlit
Community Cloud, sans installation locale.

- Application : https://tunisian-accounting-rag.streamlit.app/
- Code source : https://github.com/mohamedkhalilkhelifi20/tunisian-accounting-rag
- Service d'inférence : https://huggingface.co/spaces/mohamed-khalil12/projet-comptaIA

Le fonctionnement dépend de la disponibilité et des quotas
des services externes.

## 3. Architecture

### 3.1. Offline — Document Processing & Indexing

```mermaid
flowchart LR
    P["NC01–NC05"] --> A1["A1<br/>Extraction et nettoyage"]
    A1 --> A2["A2<br/>Chunking"]
    A2 --> A3["A3<br/>Embedding 8B"]
    A3 --> DB[("A4<br/>Qdrant")]
```

Les notebooks préparent les documents, construisent les chunks et leurs métadonnées, calculent les embeddings puis alimentent la collection Qdrant. Cette opération est indépendante des requêtes utilisateur : les documents ne sont pas réencodés à chaque question.

### 3.2. Online — RAG Inference

```mermaid
flowchart TD
    UI["Streamlit — Question"] --> E["Hugging Face — Query embedding 8B"]
    E --> R["A5 — Recherche dense Top 100"]
    DB[("Qdrant Cloud")] --> R
    R --> RR["Hugging Face — Reranking 8B / Top 5"]
    RR --> C["A6 — Contexte structuré"]
    C --> L["A7 — LLM multi-fournisseur"]
    L --> V["Validation du format et des références"]
    V --> O["Réponse, sources et diagnostic"]
```

L'application encode la question, interroge Qdrant, reclasse les candidats, prépare le contexte et appelle le modèle sélectionné. Le pipeline contrôle le contrat de réponse et les identifiants des citations avant affichage. Les contrôles techniques ne constituent pas une validation sémantique ou comptable exhaustive.

### 3.3. Experimental Evaluation

```mermaid
flowchart LR
    D["DEV120"] --> B["Benchmarks A2–A7"]
    B --> F["Configuration figée"]
    T["TEST100 indépendant"] --> A8["A8 — Évaluation"]
    F --> A8
    A8 --> M["Métriques et analyse des erreurs"]
```

La configuration expérimentale A8 utilise le reranker **1B**, contrairement à l'application qui utilise le **8B**. Les résultats A8 ne mesurent donc pas directement les performances du déploiement Streamlit.

## 4. Corpus documentaire

| Norme | Intitulé | Fichier | Pages physiques |
|---|---|---|---:|
| NC01 | Norme comptable générale | `NC_01.pdf` | 68 |
| NC02 | Capitaux propres | `nct-02.pdf` | 5 |
| NC03 | Revenus | `nct-03.pdf` | 5 |
| NC04 | Stocks | `nct-04.pdf` | 6 |
| NC05 | Immobilisations corporelles (nouvelle version) | `NC05nouv.pdf` | 16 |
| **Total** | | | **100** |

Sources de téléchargement : [NC01 — OECT](https://oect.org.tn/wp-content/uploads/2023/01/NC_01.pdf), [NC02](https://cmmtunisie.com.tn/doc.php?id=nct-02), [NC03](https://cmmtunisie.com.tn/doc.php?id=nct-03), [NC04](https://cmmtunisie.com.tn/doc.php?id=nct-04), [NC05 — Procomptable](https://www.procomptable.com/normes/NC05nouv.pdf). Les liens peuvent évoluer. Placer les PDF sous `corpus/` avec les noms indiqués si leur redistribution n'est pas autorisée. Les droits des documents originaux restent ceux de leurs titulaires.

## 5. Organisation du dépôt

```text
mini-projet-rag/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example                 # modèle de configuration à ajouter
├── assets/
│   └── style.css
├── corpus/                      # cinq PDF ou accès documenté
├── notebooks/
│   ├── A1_document_processing/
│   │   ├── A1_01_parsing_benchmark.ipynb
│   │   ├── A1_02_final_extraction.ipynb
│   │   ├── A1_03_data_cleaning.ipynb
│   │   └── A1_04_document_structure.ipynb
│   ├── A2_chunking/
│   │   ├── A2_01_chunking_benchmark.ipynb
│   │   └── A2_02_table_normalization.ipynb
│   ├── A3_embeddings/
│   │   ├── a3_01_embedding-benchmark.ipynb
│   │   └── a3_02_embedding-evaluation.ipynb
│   ├── A4_vector_storage/
│   │   └── a4-vector-store.ipynb
│   ├── A5_retrieval/
│   │   ├── a5_01_retrieval_benchmark.ipynb
│   │   └── A5_02_retrieval.ipynb
│   ├── A6_context_augmentation/
│   │   ├── A6_context_augmentation.ipynb
│   │   └── context_builder.py
│   ├── A7_answer_generation/
│   │   └── a7-answer-generation.ipynb
│   └── A8_final_evaluation/
│       └── a8-final-evaluation.ipynb
├── prompts/
│   └── rag_system.txt
├── services/
│   ├── embedding_service.py
│   ├── qdrant_service.py
│   ├── reranking_service.py
│   ├── context_builder.py
│   ├── llm_service.py
│   └── rag_pipeline.py
├── ui/
└── tests/
```

## 6. Pipeline expérimental

### 6.1. Dataset Preparation

| Jeu | Rôle |
|---|---|
| DEV120 | Sélection et comparaison des configurations documentaires et de recherche |
| DEV45 | Sous-ensemble DEV utilisé pour la comparaison des LLM en A7 |
| TEST100 | Évaluation multidocument indépendante en A8 |
| TEST historique NC01 (89 questions) | Jeu historique conservé séparément |

Les qrels associent les questions aux passages pertinents et permettent de mesurer la couverture des preuves. Les manifestes et contrôles d'intégrité documentent les versions des jeux. Aucun réglage a posteriori sur TEST100 ne fait partie du protocole. Les références qualitatives ne sont pas présentées comme validées par un expert-comptable.

### 6.2. A1 — Document Processing (4 notebooks)

| Sous-phase | Notebook | Responsabilité |
|---|---|---|
| A1.01 | `A1_01_parsing_benchmark.ipynb` | Comparer les extracteurs PDF, y compris la récupération des tableaux. |
| A1.02 | `A1_02_final_extraction.ipynb` | Extraire le texte et les tableaux avec pdfplumber, compléter les cas particuliers. |
| A1.03 | `A1_03_data_cleaning.ipynb` | Normaliser Unicode et espaces, supprimer les répétitions parasites, traiter les jonctions de pages. |
| A1.04 | `A1_04_document_structure.ipynb` | Reconstruire titres, paragraphes, notes, tableaux et provenance. |

**Entrée :** cinq PDF. **Sortie :** corpus canonique structuré, 3 958 blocs nettoyés, 12 tableaux et 51 blocs de notes. Les références de pages et les montants doivent rester traçables.

### 6.3. A2 — Chunking & Table Normalization (2 notebooks)

- `A2_01_chunking_benchmark.ipynb` : comparer les stratégies de segmentation, leurs tailles et leurs frontières documentaires.
- `A2_02_table_normalization.ipynb` : normaliser les tableaux et conserver leurs relations avec le texte.

**Configuration retenue :** M07 structure-aware, `cl100k_base`, cible 512 tokens, overlap nul. Les tableaux atomiques peuvent dépasser cette cible. Les chunks conservent leurs identifiants, pages et métadonnées. **Sortie : 300 chunks** destinés à A3.

### 6.4. A3 — Embedding Benchmark & Evaluation (2 notebooks)

- `a3_01_embedding-benchmark.ipynb` : comparer les encodeurs, générer les représentations vectorielles et contrôler dimensions et normalisation.
- `a3_02_embedding-evaluation.ipynb` : évaluer les représentations sur DEV et documenter la sélection du modèle candidat.

**Configuration finale :** `nvidia/Nemotron-3.5-Embed-8B-BF16`, 4 096 dimensions, normalisation L2, préfixes `query: ` et `passage: `. Les vecteurs et la configuration finale alimentent A4. Le nom du checkpoint ne suffit pas à garantir la parité numérique entre deux backends d'inférence.

### 6.5. A4 — Vector Storage (1 notebook)

`a4-vector-store.ipynb` crée ou synchronise la collection `accounting_standards`, associe chaque vecteur à son payload documentaire et contrôle l'intégrité de l'index.

**Configuration :** 300 vecteurs Float32, dimension 4096, distance Cosine et recherche exacte. Les résultats A4 permettent de restaurer la collection sans recalculer les embeddings documentaires.

### 6.6. A5 — Retrieval & Neural Reranking (2 notebooks)

- `a5_01_retrieval_benchmark.ipynb` : comparer la recherche dense, BM25, les approches hybrides et le reranking.
- `A5_02_retrieval.ipynb` : consolider les résultats, valider et exporter la configuration finale.

**Configuration expérimentale :** recherche dense Top 100, reranker Nemotron 1B, Top 5 final. Le reranker 8B du déploiement constitue une configuration distincte. Les résultats de recherche et la configuration servent à construire les contextes A6.

### 6.7. A6 — Context Augmentation (1 notebook + module Python)

`A6_context_augmentation.ipynb` et `context_builder.py` construisent les contextes structurés à partir des passages classés. Le traitement conserve les références numérotées, les métadonnées, l'ordre des passages et les relations documentaires utiles ; il déduplique les passages et applique un budget de 8 192 unités selon un compteur proxy (non assimilable au tokenizer natif de chaque LLM).

**Sortie :** contextes documentaires structurés pour A7 et module réutilisable en A8 et dans l'application.

### 6.8. A7 — Answer Generation (1 notebook final)

`a7-answer-generation.ipynb` compare les configurations locales (GGUF/llama.cpp) et API sur DEV45. Les réponses sont évaluées selon la correction, l'ancrage documentaire, la complétude, les citations et le comportement attendu. Les calculs et hallucinations sont analysés séparément. Les échecs sont comptés à zéro dans le score opérationnel ; les classements API et local restent distincts.

**Résultat :** 624 réponses valides évaluées sur 720 attendues, pour 16 configurations. Les analyses et la sélection DEV sont conservées dans les ressources A7 ; aucune validation par un expert-comptable n'est revendiquée.

### 6.9. A8 — End-to-End Evaluation (1 notebook final)

`a8-final-evaluation.ipynb` évalue la configuration figée sur TEST100. Les trois configurations locales et cinq API partagent les contextes préparés pour les 100 questions.

| Mode | Rôle |
|---|---|
| `PREPARE` | Encoder les questions, rechercher, reclasser et construire les contextes. |
| `API_ONLY` | Générer les réponses API avec reprise des résultats existants. |
| `LOCAL_ONLY` | Générer les réponses locales avec llama.cpp. |
| `EVALUATE` | Calculer les métriques, intégrer la relecture et analyser les erreurs. |
| `EXPORT` | Exporter les résultats, figures, rapports et empreintes. |

**Résultat :** 339 réponses valides relues (289 locales et 50 API). L'analyse distingue la qualité de la recherche, l'exploitation des preuves, la qualité des réponses et les défaillances techniques. Les résultats sont présentés en section 11.

## 7. Technologies et configuration

| Composant | Technologie |
|---|---|
| Application | Python, Streamlit |
| Extraction | pdfplumber, PyMuPDF en complément |
| Tokenisation | tiktoken |
| Embeddings | Sentence Transformers, NVIDIA Nemotron 8B |
| Index | Qdrant Cloud, Cosine |
| Inférence embedding/reranking | Hugging Face Spaces, Gradio Client |
| Génération | API compatibles OpenAI, Ollama |
| Expériences locales | llama.cpp, modèles GGUF, notebooks Kaggle |
| Configuration | python-dotenv |

### Distinction entre expérimentation et déploiement

| Paramètre | A8 — expérimentation | Application Streamlit |
|---|---|---|
| Embedding | Nemotron-3.5-Embed-8B-BF16 | Même famille et identifiant |
| Reranker | Nemotron-3.5-Rerank-1B-BF16 | Nemotron-3.5-Rerank-8B-BF16 |
| Retrieval | Top 100 → Top 5 | Top 100 → Top 5 |
| Qwen 27B | GGUF UD-Q4_K_M via llama.cpp | API GroqCloud ou modèle Ollama configuré |

Les métriques A8 concernent la configuration expérimentale figée. La parité numérique entre les backends d'embedding et les performances du reranker 8B déployé n'ont pas été établies par un nouveau benchmark TEST100. Les résultats locaux GGUF ne sont pas assimilés à ceux du modèle API.

## 8. Installation et lancement

### Prérequis

- Python 3.13 utilisé pour le développement de l'application ; Git et accès Internet.
- Une collection Qdrant contenant les vecteurs et payloads compatibles.
- Un Hugging Face Space exposant les endpoints `/embed` et `/rerank`.
- Au moins un fournisseur LLM configuré. Un GPU local n'est pas requis pour le parcours API ; les benchmarks locaux demandent davantage de ressources.

### Cloner le dépôt

```bash
git clone https://github.com/mohamedkhalilkhelifi20/tunisian-accounting-rag.git
cd tunisian-accounting-rag
```

### Créer l'environnement virtuel

Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux / macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configurer les variables d'environnement

Créer un fichier `.env` à la racine (ou copier `.env.example` lorsqu'il est fourni). Ne jamais publier les valeurs réelles.

```dotenv
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=accounting_standards
HF_SPACE_ID=mohamed-khalil12/projet-comptaIA
HF_TOKEN=
GROQ_API_KEY=
OPENROUTER_API_KEY=
NVIDIA_API_KEY=
GEMINI_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434
```

Renseigner Qdrant et Hugging Face, puis uniquement la clé du fournisseur de génération choisi. Les clés sont personnelles ; aucun accès privé n'est fourni dans le dépôt. Le Space de référence est [projet-comptaIA](https://huggingface.co/spaces/mohamed-khalil12/projet-comptaIA). Son accessibilité et ses quotas dépendent de la plateforme.

### Service Hugging Face — embedding et reranking

Le Space de référence expose deux endpoints Gradio : `/embed` pour l'encodage d'une question et `/rerank` pour le reclassement des passages. L'application utilise `gradio-client` et vérifie notamment les dimensions et la cohérence des résultats. Le code du Space et ses dépendances doivent rester accessibles pour une reconstruction autonome. Le GPU est distant ; la disponibilité et les quotas ne sont pas garantis.

### Préparer Qdrant

Créer un compte et une collection personnelle via [Qdrant Cloud](https://cloud.qdrant.io/). Utiliser le notebook A4 avec les résultats A3 compatibles, ou restaurer les vecteurs et payloads de l'archive A4. Vérifier la dimension 4096, la distance Cosine, les 300 points et les métadonnées. Une collection vide ne permet pas d'utiliser le chatbot. Ne pas mélanger des embeddings de modèles incompatibles.

### Démarrer l'application

```bash
python -m streamlit run app.py
```

Ouvrir `http://localhost:8501`. Choisir un fournisseur et un modèle disponibles, puis saisir une question. Activer le diagnostic pour examiner les passages transmis au LLM.

## 9. Modèles de génération configurés

| Fournisseur | Modèles proposés |
|---|---|
| GroqCloud | Qwen 3.8 27B, GPT-OSS 120B, GPT-OSS 20B |
| OpenRouter | GLM 5.3, NVIDIA Nemotron Super VL |
| NVIDIA API | Nemotron Ultra |
| Google Gemini | Gemini Hydrogen, Gemini Flash |
| Ollama | Qwen 3.8 27B via le modèle local `nixam-qwen` |

Les identifiants exacts sont définis dans `config.py`. Pour Ollama, installer le serveur et préparer le modèle portant le nom configuré avant de sélectionner ce fournisseur. La présence d'un modèle dans le menu ne garantit pas sa disponibilité, sa gratuité ni son quota. Le parcours GroqCloud est celui utilisé pour les essais de l'interface.

## 10. Exemples d'utilisation

| Question | Comportement attendu |
|---|---|
| Comment évaluer les stocks à la clôture ? | Réponse documentée par NC04. |
| Qu'est-ce qu'un fonds de dotation ? | Définition fondée sur NC02. |
| Qu'est-ce qu'un fonds de dotation et quel compte utiliser ? | Croisement des passages NC01 et NC02. |
| Que faire lorsque la valeur de réalisation nette est inférieure au coût ? | Explication de la règle d'évaluation et références. |
| Quel est le taux de TVA applicable aux services informatiques selon la loi de finances 2027 ? | Signalement d'insuffisance documentaire ou de hors-périmètre ; aucune règle fiscale inventée. |

Ces exemples décrivent le comportement attendu, pas une garantie de réussite pour toute reformulation.

### Aperçu de l'application

L'interface Streamlit propose un sélecteur de fournisseur et de modèle, une nouvelle discussion, une zone de question et une réponse accompagnée de sources. Le mode diagnostic permet de consulter les passages effectivement transmis au LLM et les compteurs du pipeline. Les captures réelles peuvent être ajoutées sous `assets/` après vérification de l'absence de données confidentielles ; aucune image fictive n'est utilisée ici.

## 11. Résultats expérimentaux

### A7 — DEV45

624 réponses valides évaluées sur 720 attendues (16 configurations). Gemma 4 26B-A4B et Qwen 3.8 27B obtiennent tous deux environ 1,938/2 en local ; Gemma est départagé par le nombre d'hallucinations. Nemotron Ultra obtient 1,911/2 parmi les API éligibles. Les comparaisons multiples ne démontrent pas de supériorité statistique nette après correction de Holm.

### A8 — TEST100

Sur les 94 questions évaluables pour le retrieval :

| Indicateur | Résultat |
|---|---:|
| Full Evidence — dense Top 5 | 94,68 % |
| Full Evidence — dense Top 100 | 100 % |
| Full Evidence — reranking Top 5 | 93,62 % |
| Full Evidence — contexte final | 93,62 % |

La métrique Full Evidence mesure la proportion de questions pour lesquelles toutes les preuves requises sont couvertes. Les valeurs ci-dessus proviennent de `retrieval/retrieval_metrics.json` dans les résultats finaux A8.

Le reranking 1B n'améliore pas la couverture complète des preuves sur ce test : une perte et 93 cas inchangés. Aucun contexte n'a été tronqué par le budget.

| Modèle local | Réponses valides / 100 | Score opérationnel / 100 | Hallucinations parmi les valides |
|---|---:|---:|---:|
| Qwen 3.8 27B | 99 | 93,40 | 3,0 % |
| Gemma 4 26B-A4B | 98 | 91,30 | 4,1 % |
| Gemma 4 12B | 92 | 84,80 | 5,4 % |

Le score opérationnel est la moyenne des cinq critères de qualité ramenée sur 100, avec échec compté à zéro. Le seuil d'éligibilité est de 95 % de réponses valides. Qwen est le premier local éligible, mais présente une erreur critique ; l'écart avec Gemma 26B n'est pas statistiquement établi. Aucun modèle API n'atteint le seuil d'éligibilité sur TEST100 : Nemotron Super VL fournit 50 réponses valides sur 100, les autres configurations API n'ont pas fourni de réponse valide dans ce run.

Au total, 339 réponses valides ont été relues. **L'évaluation qualitative est assistée par IA et non validée par un expert-comptable.** Ces résultats ne constituent pas une certification comptable.

## 12. Reproductibilité des expériences

Les 14 notebooks documentent la démarche. Les dépendances propres aux expériences (GPU, bibliothèques de parsing, modèles, llama.cpp) sont distinctes des dépendances minimales de l'application. Consulter leurs cellules d'installation, configurations, manifestes et instructions avant exécution.

Les ressources suivantes doivent être conservées ou rendues accessibles avec des instructions de téléchargement pour une reproduction complète :

| Ressource | Utilisation |
|---|---|
| Corpus PDF | Entrée A1 |
| A1_results.zip | Corpus canonique pour A2 |
| Résultats A2 définitifs | Chunks et tables pour A3 |
| Résultats A3 définitifs | Vecteurs et configuration pour A4 |
| A4_results.zip | Reconstruction de Qdrant et entrée A5/A8 |
| A5_results.zip | Configuration et résultats retrieval pour A6/A8 |
| A6_results.zip | Contextes DEV et builder pour A7/A8 |
| DEV120 et qrels | Sélection des configurations sur DEV |
| TEST100_results.zip | Évaluation indépendante A8 |
| A7_FINAL_results.zip et analyses DEV45 | Réponses, notation et sélection A7 |
| A8_FINAL_results.zip | Résultats, métriques, manifestes et rapport A8 |

Les noms d'archives sont des noms de référence ; utiliser les versions finales correspondant aux manifestes. Les archives intermédiaires explicitement requises par un notebook doivent également être disponibles. Leur présence dans le dépôt et leurs liens de téléchargement restent à compléter si elles ne sont pas publiées avec le code. Les chemins Kaggle des notebooks peuvent nécessiter une adaptation à l'environnement du lecteur.

Pour reproduire A8, exécuter les modes `PREPARE`, `API_ONLY`, `LOCAL_ONLY`, `EVALUATE`, puis `EXPORT` selon les instructions du notebook. Réutiliser les checkpoints et contextes existants plutôt que recalculer les réponses valides. Les résultats API peuvent varier avec les quotas et les versions de service. Les évaluations qualitatives nécessitent une relecture ; elles ne sont pas intégralement reproductibles par un simple calcul automatique.

## 13. Sécurité et limites

- Ne jamais versionner `.env`, les tokens, les clés API ou les sorties de notebooks contenant des secrets.
- Les questions et passages peuvent être transmis aux fournisseurs externes choisis. Ne pas utiliser de données clients confidentielles dans cette version.
- Le corpus est limité à cinq normes ; aucune synchronisation législative ou fiscale en temps réel n'est intégrée.
- La recherche peut manquer un passage nécessaire ; la génération peut être partielle ou erronée malgré les contrôles.
- La validation du format et des identifiants de citation ne garantit pas la vérité comptable de chaque affirmation.
- Les services distants peuvent imposer des quotas, des délais ou des coûts. Aucun fonctionnement gratuit illimité n'est garanti.

## 14. Perspectives

Enrichissement du corpus, recherche hybride, ajustement dynamique du Top-K, cache, amélioration de la validation sémantique des citations, calculs déterministes et validation par un expert-comptable. Ces éléments sont des perspectives, et non des fonctionnalités déclarées comme déjà réalisées.

## 15. Références techniques

- [Streamlit](https://docs.streamlit.io/) — interface applicative.
- [Qdrant](https://qdrant.tech/documentation/) — stockage et recherche vectorielle.
- [Nemotron Embed 8B](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) — encodeur documentaire.
- [Nemotron Rerank 1B](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) — configuration expérimentale.
- [Nemotron Rerank 8B](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) — configuration applicative.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — inférence locale expérimentale.
- Rapports expérimentaux : `A7_analyse_DEV45.md`, `A7_analyse_comparative_DEV45.md`, `reports/A8_final_report.md` (dans l'archive finale A8).

## 16. Auteurs

Mini-projet académique — Retrieval-Augmented Generation appliqué aux normes comptables tunisiennes. Les noms des membres du groupe et de l'établissement sont à renseigner conformément à la fiche-réponse.
