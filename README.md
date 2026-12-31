# Assistant juridique RAG — Code du travail marocain (loi n° 65-99)

Pipeline RAG qui répond à des questions de droit du travail marocain **en citant les articles sources**, et qui **refuse** de répondre quand l'information n'est pas dans le corpus.

- **Corpus** : Code du travail, version consolidée officielle au **26 octobre 2011** (portail Adala du ministère de la Justice), 589 articles.
- **Recherche** : hybride dense (BGE-m3, recherche exacte) + lexicale (BM25), fusion RRF, reranking (bge-reranker-v2-m3) ; compréhension de la question sans LLM (arabe, fautes de frappe, questions multiples, « article N »).
- **Génération** : générateur interchangeable (API Groq ou Gemini, ou Qwen2.5-7B-Instruct 4 bits en local), en **streaming**, avec des garde-fous **vérifiés par le code** sur le texte complet.
- **Évaluation** : Recall@k / MRR sur deux jeux vérifiés automatiquement contre le corpus, jeux de robustesse (arabe, fautes, questions multiples), citations et refus, latence par étape (moyenne, p50, p95), RAGAS.

> **État des résultats.** Tous les chiffres de ce README sont **mesurés** (fichiers `results/`), aucun n'est estimé. Le jugement RAGAS est **incomplet** : le quota gratuit du juge Gemini a arrêté l'exécution après 2 scores (n indiqué dans `results/ablations.md`).

### Phase 2 — optimisation (résumé, Tesla T4)

| | Origine | **Optimisée** |
|---|---|---|
| Recherche (dense+BM25+reranker), moyenne / p95 | 395 / 471 ms | **202 / 274 ms** |
| Premier mot affiché après la question (Groq) | ≈ 1,2 s (réponse entière) | **0,65 s** (streaming) |
| Recall@1 / Recall@5 / MRR (40 questions) | 0,825 / 0,938 / 0,899 | 0,825 / **0,963** / 0,902 |
| Recall@5 mots-clés (22) | 1,000 | 1,000 |
| Précision des citations, Groq (stricte / élargie, voir § 5.4) | 0,917 / 0,987 | 0,906 / 0,974 |
| Refus correct hors périmètre | 100 % | 100 % |
| Reranker sur GTX 1650 Ti (4 Go) | 19 s | **3,3 s** |

Détail, graphiques et choix techniques : [section 5](#5-optimisation-phase-2) et [docs/CHOIX_TECHNIQUES.md](docs/CHOIX_TECHNIQUES.md).

---

## Sommaire
1. [Démarrage rapide](#1-démarrage-rapide)
2. [Architecture](#2-architecture)
3. [Décisions techniques](#3-décisions-techniques)
4. [Résultats](#4-résultats)
5. [Optimisation (phase 2)](#5-optimisation-phase-2)
6. [Limitations](#6-limitations)
7. [Reproductibilité](#7-reproductibilité)
8. [Structure du dépôt](#8-structure-du-dépôt)

---

## 1. Démarrage rapide

### Google Colab (GPU T4) — recommandé
1. Copier dans `MyDrive/rag-code-travail-maroc` : `src/`, `tests/`, `data/raw/code-du-travail-fr.pdf`, `data/eval/`, `requirements.txt` et `app.py`.
2. Dans les *Secrets* Colab (icône clé), ajouter `GROQ_API_KEY` et/ou `GEMINI_API_KEY`, puis activer l'accès au notebook.
3. Ouvrir `notebook_colab.ipynb`, choisir *GPU T4*, puis exécuter les cellules dans l'ordre. Le notebook ne fait qu'**orchestrer** : tout le code est dans `src/`.

### Kaggle (GPU T4) — notebook final : `notebook_kaggle_optimise.ipynb`
Il enchaîne tout : environnement, parsing, index, tests, évaluation du retrieval, comparaison
origine / optimisée (latence par étape, qualité, robustesse), génération Groq, rapports,
graphiques et démonstration. `notebook_kaggle.ipynb` reste le notebook de la phase 1 (RAGAS).

1. En local, créer l'archive à téléverser : `python tools/package_kaggle.py` crée `dist/rag-code-travail-maroc.zip` (code, tests, PDF, jeux d'évaluation ; sans `.venv/` ni `.env`).
2. Sur Kaggle, *Datasets → New Dataset* : téléverser ce zip.
3. *Code → New Notebook → File → Import Notebook* : importer `notebook_kaggle_optimise.ipynb` (ou `notebook_kaggle.ipynb`), puis *Add Input* → ajouter le Dataset.
4. *Settings* : **Accelerator = GPU T4 x2** et **Internet = On** (compte vérifié par téléphone requis).
5. *Add-ons → Secrets* : `GROQ_API_KEY` et/ou `GEMINI_API_KEY`, avec l'accès coché pour ce notebook.
6. *Run All*. Le projet est copié dans `/kaggle/working`.

**Pourquoi un environnement isolé ?** Kaggle et Colab fournissent Python 3.12-3.13 et un torch récent (constaté sur Kaggle : Python 3.13, torch 2.11 / CUDA 13). Avec eux, `pip install -r requirements.txt` échoue : `numpy==1.26.4`, par exemple, n'existe pas pour Python 3.13. Les deux notebooks recréent donc avec `uv` l'environnement exact validé en local (Python 3.10, `torch==2.5.1`, `requirements.txt`), puis lancent tous les scripts avec cet interpréteur. Les démonstrations passent par `src/demo.py`. On a vérifié que toutes les versions épinglées existent pour Linux et Python 3.10.

Suite de l'étape 6 : La dernière cellule crée `results.zip`, à télécharger, car `/kaggle/working` est effacé à la fin d'une session interactive. Pour conserver les sorties, utiliser *Save Version → Save & Run All*.

### En local
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (source .venv/bin/activate sous Linux)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
cp .env.example .env                                   # puis renseigner les clés (fichier ignoré par git)

python src/parse_code.py && python src/validate_parse.py      # étape 1 + porte de qualité
python src/index.py                                           # étape 2
python src/verify_questions.py && python src/verify_questions.py --keywords
python src/eval_retrieval.py                                  # étape 4
python src/eval_retrieval.py --questions data/eval/keyword_queries.json --name retrieval_keywords
python src/eval_rag.py all                                    # étape 6 (clé d'API requise pour RAGAS)
python app.py                                                 # interface : http://127.0.0.1:7860 (Groq si clé valide, sinon local)
python -m unittest discover -s tests                          # 138 tests (G6 : modèle NLI sur CPU, sans LLM)
python src/benchmark.py retrieval --label optimise --runs 3 --robustness   # benchmark (phase 2)
python tools/make_charts.py                                   # graphiques avant / après
```

**Quel générateur ?** Par défaut (`--generator auto`), l'app utilise **Groq (gpt-oss-120b)** si
`GROQ_API_KEY` est valide dans `.env`, sinon **Qwen2.5-1.5B en local**. Elle bascule aussi sur le
local si Groq échoue en cours de route (quota, réseau), et le signale sous la réponse. La clé
est relue à chaque question : une clé collée dans `.env` pendant que l'app tourne est prise en
compte sans redémarrage. Elle n'est jamais affichée ni écrite dans les journaux. Pour en créer
une : console.groq.com → API Keys ; une clé Groq commence par `gsk_`.

| Option / variable | Effet |
|---|---|
| `--generator groq\|gemini\|qwen\|gguf` | force un générateur (sans bascule) |
| `--local-model Qwen/Qwen2.5-1.5B-Instruct` | modèle local de secours en mode `auto` |
| `--no-verify` | désactive G6 (vérification du fond) : retour au comportement précédent |
| `RAG_RERANK_DEVICE=cpu\|cuda` | force l'emplacement du reranker (mesuré : le GPU reste plus rapide, § 10 des choix techniques) |
| `RAG_VERIFY_DEVICE=cpu\|cuda` | emplacement du modèle NLI de G6 (CPU par défaut, pour laisser le GPU au reranker) |

Retour complet à la version d'avant la phase 3 : les fichiers d'origine sont dans
`backups/avant_verification_2026-12-13/`.

### Interface (refonte du 14/12/2026)
- **Barre latérale** : nouvelle conversation, historique (conservé dans le navigateur, chiffré),
  suppression de la conversation ouverte, paramètres, mention « Code du travail marocain – Loi 65-99 ».
  Plus aucune information technique (GPU, modèle, clé d'API) : elles partent dans le journal du serveur.
- **Réponse** : texte en Markdown, puis « Sources juridiques » (une carte dépliable par article
  réellement cité), puis l'avertissement juridique, puis les actions **Copier** et **Sources**.
  Pendant la génération : « Analyse de votre question… », puis le brouillon diffusé au fil de l'eau,
  remplacé par la réponse vérifiée.
- **Refus et pannes, toujours distingués** :

  | Situation | Carte | Action |
  |---|---|---|
  | hors du droit du travail | « Question hors du périmètre » (bleu) | — |
  | source absente du corpus (jurisprudence…) | « Source non couverte » (bleu) | — |
  | question trop générale | « Question à préciser » (bleu) | — |
  | aucun article suffisant, réponse rejetée par les garde-fous | « Informations insuffisantes » (bleu, avec le motif) | — |
  | saisie de moins de 3 lettres ou chiffres | « Question trop courte » (orange) | — |
  | réseau, quota, service, modèle | « Connexion impossible », « Service momentanément saturé », « Service indisponible », « Impossible de générer une réponse » (rouge) | **Réessayer** |
  | serveur injoignable depuis le navigateur | bandeau « Connexion impossible » | **Recharger la page** |

  Le détail d'une panne (type, message) est écrit dans le journal du serveur, jamais affiché ni
  enregistré dans le navigateur.
- **Paramètres** : modèle (seulement ceux que le serveur peut charger), affichage des sources,
  langue ; dans « Recherche (avancé) » : mesures et détails techniques (masqués par défaut) et
  composants de la recherche.
- Ancienne interface : `backups/avant_refonte_ui_2026-12-14/`.

### Déploiement
| Variable / option | Effet |
|---|---|
| `HOST` (ou `--host`) | adresse d'écoute ; `0.0.0.0` dans un conteneur ou derrière un reverse proxy (défaut `127.0.0.1`) |
| `PORT` (ou `--port`) | port (défaut 7860) ; `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` sont aussi reconnus |
| `APP_AUTH` | accès protégé : `utilisateur:motdepasse` (plusieurs, séparés par des virgules) |
| `GROQ_API_KEY` | dans `.env` ou les secrets de l'hébergeur ; jamais envoyée au navigateur |
| `GRADIO_ROOT_PATH` | préfixe d'URL si l'app est servie sous un sous-chemin (lu par Gradio) |

La page ne contient aucune adresse `localhost`, aucun chemin du serveur (logo et icônes sont en
ligne) et aucune clé : un test le vérifie (`TestRefonteUI.test_page_exposes_no_server_path_or_secret`).
Les erreurs Python ne sont pas envoyées au navigateur (`show_error=False`) et l'API Gradio n'est pas
documentée publiquement (`show_api=False`). La file d'attente traite une question à la fois
(`default_concurrency_limit=1`), car le modèle local et le reranker partagent un seul GPU.

---

## 2. Architecture

```mermaid
flowchart LR
    PDF[PDF officiel<br/>201 pages] -->|pdfplumber<br/>typographie| ART[articles.json<br/>589 articles + métadonnées]
    ART -->|porte de qualité| VAL{validate_parse}
    ART -->|1 article = 1 chunk<br/>sous-découpe > 1500 car.| CH[604 chunks<br/>en-tête répété]
    CH --> EMB[BGE-m3<br/>recherche exacte]
    CH --> BM[BM25<br/>+ jetons art&lt;N&gt;]
    Q[Question] --> QU[Compréhension<br/>arabe · fautes · multi]
    QU -->|« article N »| ART2[Voie directe]
    QU --> EMB & BM
    EMB -->|top 50| RRF[RRF k=60]
    BM -->|top 50| RRF
    RRF -->|top 20| RR[bge-reranker-v2-m3]
    RR -->|score < 0,01 : G4| REF
    RR -->|top 5 articles<br/>texte intégral| GEN[Générateur en streaming<br/>Groq / Gemini / Qwen 4 bits]
    ART2 --> GEN
    GEN --> G{Garde-fous G1-G5<br/>sur le texte complet}
    G -->|cité| ANS[Réponse + articles cités<br/>+ disclaimer]
    G -->|sinon| REF[Refus explicite]
```

Chaque composant de la recherche (dense, BM25, reranking) **s'active par paramètre** (`RetrieverConfig`). C'est ce qui permet les ablations, que l'on peut aussi rejouer en direct dans l'interface (« Paramètres avancés »).

---

## 3. Décisions techniques

### 3.1 Parsing : s'appuyer sur la typographie, pas sur des expressions régulières (`src/parse_code.py`)
Le PDF a été produit depuis Word, avec une typographie stable que l'on peut exploiter :

| Élément | Police / taille |
|---|---|
| Corps des articles | Book Antiqua 14 pt |
| Intitulés (Livre, Titre, Chapitre, Section, Article) | gras 14–18 pt |
| Appels de note en exposant | 9–10 pt |
| Notes de bas de page | Times New Roman 12 pt |

Le parseur filtre les caractères **par police et par taille** avant d'en lire le texte. Cela règle des cas qu'une approche purement textuelle aurait mal traités :

- **« Article 256³⁵ »** : une extraction naïve donne `Article 25635`. Ici, l'exposant est retiré et rattaché à son article comme note.
- **Pieds de page** (`- N -`) et **zone des notes** : exclus du corps du texte. Les 102 notes sont conservées comme métadonnées. Leur numérotation continue sur tout le document permet de distinguer le début d'une note d'une ligne de continuation qui commence par une date.
- **Articles abrogés** : `statut = abrogé` pour l'art. 256, `partiellement_abrogé` pour l'art. 32 (alinéa remplacé par `[…]`). Le statut est déduit des notes « Abrogé par… ».
- **Articles sur plusieurs pages** (100 articles) : les lignes sont lues en un flux continu d'une page à l'autre.
- **Intitulés sur deux lignes** : les lignes grasses consécutives sont fusionnées.
- **Coquilles de numérotation** : « Chapitre Il » et « Section Ill » sont normalisés en II et III.
- **Deux intitulés d'articles ne sont pas en gras** dans le PDF (art. 156 et 458). Ils ne sont acceptés que s'ils occupent seuls leur ligne **et** suivent immédiatement l'article précédent dans la numérotation.
- **Appel de note composé en taille normale** (art. 586, « professionnels102 ») : récupéré par une passe dédiée.

**Porte de qualité** (`src/validate_parse.py`, code de sortie 1 en cas d'échec) : **589 articles, de 1 à 589, sans trou ni doublon**. Un comptage indépendant sur le texte brut du PDF donne aussi 589.

Les Livres IV à VII **n'ont pas de Titres dans le texte officiel** : on y passe directement du Livre au Chapitre. Pour ces 115 articles, `titre = null`, et le validateur vérifie dans le PDF brut que ces Livres ne contiennent vraiment aucun intitulé « Titre ».

### 3.2 Découpage : par article, jamais par nombre fixe de caractères (`src/index.py`)
- **Un article = un chunk.** Les 12 articles de plus de **1 500 caractères** sont sous-découpés aux frontières de paragraphes (de phrases seulement si un paragraphe dépasse seul la limite). Cela donne 604 chunks.
- **Pourquoi 1 500 ?** Ce n'est pas une limite de BGE-m3 (8 192 jetons), mais du reranker. Celui-ci est utilisé avec `max_length = 512` jetons pour la requête et le passage ensemble, et 1 500 caractères de français juridique font environ 400 à 450 jetons XLM-R.
- **En-tête répété** dans chaque sous-chunk : chemin hiérarchique, intitulés, `Article 586 (partie 2/5)`. Il fait partie du texte embarqué *et* indexé par BM25, ce qui donne le contexte (« Du congé annuel payé ») à des sous-chunks qui ne le répètent pas.
- **Article abrogé** : il est indexé avec le texte de sa note d'abrogation, pour que « article 256 » retrouve « abrogé » plutôt que rien.
- **Contexte du générateur** : il reçoit l'**article complet** (jusqu'à 4 000 caractères), pas seulement le fragment retrouvé.

### 3.3 Recherche hybride
- **Dense** : BGE-m3 (révision épinglée), normalisé, en distance cosinus, stocké dans ChromaDB persisté.
  - **Constat mesuré (phase 1)** : avec les paramètres HNSW par défaut de Chroma (`search_ef = 10`), la recherche approximative ne retrouvait sur certaines requêtes que **40 %** des 5 vrais plus proches voisins. Avec `search_ef = 200` et `M = 32`, ce rappel passait à **1,000 / 0,998** (k = 5 / k = 50).
  - **Phase 2** : même réglé, HNSW donnait des résultats légèrement différents d'une exécution à l'autre. La recherche dense est désormais **exacte** (produit scalaire sur les 604 vecteurs lus dans Chroma) : déterministe, et plus rapide (0,4 ms au lieu de 4,3 ms).
- **BM25** (`rank_bm25`, k1 = 1,5, b = 0,75) avec une tokenisation propre au domaine, partagée entre l'indexation et la recherche (`src/text_utils.py`) :
  - minuscules, accents supprimés, racinisation Snowball française, liste de mots vides courte qui **garde la négation** (« ne peut excéder ») ;
  - nombres composés gardés entiers (`65-99`, `2288`, `1.11.170`) ;
  - jeton `art<N>` pour toute mention « article N » : un seul jeton rare au lieu de deux jetons très fréquents ;
  - jeton `artid<N>` émis **uniquement** pour l'article lui-même et dans la requête : l'art. 35 passe ainsi devant les articles qui ne font que le citer.
- **Fusion par Reciprocal Rank Fusion** (k = 60) : elle n'utilise que les rangs, donc pas besoin de normaliser des scores BM25 (non bornés) et cosinus, qui ne sont pas comparables.
- **Reranking** : bge-reranker-v2-m3 sur les **20** premiers candidats de la fusion (30 en phase 1), triés par longueur ; fp16 sur les GPU à tensor cores, fp32 sinon (GTX 16xx, Pascal).
- **Dédoublonnage par article** : l'article est l'unité de citation et d'évaluation.

### 3.4 Génération : « jamais hors contexte » contrôlé par le code (`src/generate.py`)
- **Interface `Generator`** avec trois implémentations : `GroqGenerator`, `GeminiGenerator` (appelés via `requests`, avec relances automatiques en cas de 429 ou de 5xx) et `QwenLocalGenerator` (4 bits NF4, décodage glouton). Température 0, seed 42.
- **Prompt système strict** : répondre uniquement depuis le contexte, citer « (article N) », reprendre les chiffres sans extrapoler, refuser avec une phrase fixe sinon, rappeler que ce n'est pas un conseil juridique.
- Un LLM peut désobéir à son prompt. **La sortie est donc vérifiée par le code** :

| Contrôle | Déclencheur | Résultat |
|---|---|---|
| G1 | le modèle refuse, explicitement ou implicitement (1re phrase du type « le contexte ne mentionne pas… ») | refus |
| G2 | aucune citation « (article N) » | refus (« non sourcée ») |
| G3 | citation d'un article absent du contexte | refus (« citation hors contexte ») |
| G4 (activé dans l'app, seuil 0,01 ; pas en arabe) | score du 1er résultat après reranking < seuil | refus, sans appel au LLM |
| G5 | réponse sans contenu : moins de 2 mots hors citations et intitulés | refus (« réponse vide ») |

- **Formes de citation acceptées.**
  - « (article N) » est toujours comptée. Si l'article est absent du contexte, G3 refuse la réponse.
  - « selon l'article N » et « (N) » ne sont comptées **que si l'article fait partie du contexte**. Un diagnostic sur Qwen2.5-1.5B a montré que les petits modèles citent souvent ainsi : exiger la forme exacte bloquait toutes les réponses, même justes et sourcées.
  - Un renvoi recopié du texte de l'article et pointant hors du contexte (« conformément à l'article 532 ») est ignoré : ce n'est pas une source.
- **G5** a été ajouté après le même diagnostic : le modèle 1.5B renvoyait parfois uniquement « (articles 348 et 494) », y compris sur une question hors périmètre, et ces réponses passaient G1 à G3.
- **G1 a été étendu aux refus implicites** pour la même raison. Sur la question sur la TVA, le modèle 1.5B a répondu « Selon le CONTEXTE, il n'y a pas mentionné de taux normal de la TVA (article 494) ». Ce n'était pas la phrase de refus attendue, et la citation d'un article du contexte suffisait à passer G2. G1 détecte maintenant une absence d'information rapportée au texte, dans la première phrase : « contexte… pas », « mentionné », « aucune information ». Une réponse négative sur le fond, comme « Il n'y a pas de préavis pendant la période d'essai », n'est pas concernée. Ce changement ne modifie aucune des 144 réponses de gpt-oss-120b évaluées.
- Le prompt donne un gabarit de citation **sans vrai numéro d'article** : avec un exemple concret (« article 188 »), le modèle 1.5B recopiait l'exemple dans ses réponses.
- La **sortie brute** du modèle est conservée pour l'analyse, et le disclaimer est garanti par le code.

### 3.5 Évaluation : rien n'est deviné
- **`data/eval/questions.json`** : 40 questions sur les 9 thèmes demandés (26 sémantiques, 12 lexicales, 2 multi-articles) et 8 hors périmètre (pénal, fiscal, famille).
  - Chaque question porte des **extraits de preuve**. `src/verify_questions.py` vérifie que ce sont des **sous-chaînes exactes** du texte de l'article attendu (55 extraits).
  - Il vérifie aussi que les réponses de référence ne citent que des articles attendus, et que les mots-clés des questions hors périmètre **n'apparaissent pas** dans le corpus.
  - Plusieurs questions hors périmètre sont des **pièges** : le vol (art. 39, 416), l'ivresse (art. 39), le mariage (art. 274) et la prescription (art. 395) existent bien dans le Code du travail, mais dans un autre contexte.
- **`data/eval/keyword_queries.json`** : 22 requêtes courtes (références d'article, nombres, termes techniques), **déclarées avant toute exécution** pour tester l'hypothèse « le dense seul rate les requêtes lexicales ». Les articles attendus sont **tous** ceux dont le texte contient la clé, ce qui est vérifié automatiquement.
- **Phase 1 : aucun paramètre n'a été réglé sur ces jeux.** En phase 2, trois choix l'ont été, faute de jeu de validation séparé, et sont signalés à chaque fois : la taille du pool du reranker (20), le seuil de G4 (0,01) et deux réglages du correcteur orthographique.
- **`data/eval/robustesse/`** (phase 2, `tools/make_robustness_sets.py`) : les 48 questions traduites en arabe, les mêmes avec fautes de frappe (graine 42), et 12 questions doubles ; mêmes articles attendus.
- **`data/eval/citations_complementaires.json`** (phase 2) : articles complémentaires acceptés pour la précision « élargie », avec la règle et une justification par article (annotés après observation des réponses).

---

## 4. Résultats

Résultats de la **phase 1**, reproductibles avec `src/eval_retrieval.py` (mesures du 28/11/2026 sur une GTX 1650 Ti). La comparaison avec la version optimisée est en [section 5](#5-optimisation-phase-2).

**Reproductibilité vérifiée** : le pipeline complet (parsing, indexation, évaluation) a été réexécuté le 29/11/2026 sur Kaggle (Tesla T4), dans l'environnement isolé Python 3.10. Les métriques des deux jeux sont **identiques à la 3e décimale** à celles des tableaux ci-dessous. Seule la latence change : le reranking prend **0,38 s par requête sur T4**, contre 18 s sur la GTX 1650 Ti.

### 4.1 Retrieval — 40 questions en langage naturel (niveau article)
| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | s/requête |
|---|---|---|---|---|---|
| dense | 0.775 | **0.988** | **0.988** | 0.888 | 0.06 |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.00 |
| dense+bm25 (RRF) | 0.650 | 0.912 | 0.938 | 0.786 | 0.07 |
| dense+bm25+rerank | **0.825** | 0.938 | 0.963 | **0.899** | 18.11 |

### 4.2 Retrieval — 22 requêtes par mots-clés
| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| dense | 0.295 | 0.523 | 0.523 | 0.455 |
| bm25 | 0.886 | 0.977 | **1.000** | 0.977 |
| dense+bm25 (RRF) | 0.477 | 0.705 | 0.886 | 0.643 |
| dense+bm25+rerank | **0.932** | **1.000** | **1.000** | **1.000** |

**Instabilité de la ligne dense+bm25 (phase 1, corrigée en phase 2).** Ces tableaux sont ceux de la phase 1. La ligne dense+bm25 des mots-clés a donné 0.705 dans certaines exécutions et 0.659 ou d'autres valeurs dans d'autres, avec le même index, sur T4 comme sur GTX 1650 Ti. La cause est la **recherche HNSW approchée** de Chroma, dont l'ordre des candidats en queue de liste (rangs 30 à 50) varie d'une exécution à l'autre ; la fusion RRF y est sensible, le reranker l'absorbe. Depuis la phase 2, la recherche dense est exacte : 3 exécutions donnent des résultats identiques (dense+bm25, mots-clés : R@5 = 0,795, en partie grâce à la voie directe « article N »).

Recall@5 par type de requête :

| Configuration | référence d'article (8) | nombre (7) | terme exact (7) |
|---|---|---|---|
| dense | 0.250 | 0.429 | 0.929 |
| bm25 | 1.000 | 1.000 | 0.929 |
| dense+bm25+rerank | 1.000 | 1.000 | 1.000 |

### 4.3 Lecture des résultats
1. **L'hypothèse lexicale est confirmée, mais seulement pour les requêtes courtes.** Sur « article 53 », la recherche dense renvoie les art. 533, 543 et 173. Sur « 36 mois », elle renvoie les articles sur la maternité. Sur les questions rédigées en phrases complètes, en revanche, la recherche dense atteint Recall@5 = 1,0, même pour celles de type lexical.
2. **Chaque recherche, prise seule, échoue sur l'un des deux types de requêtes** : le dense sur les mots-clés (Recall@5 = 0,52), BM25 sur les reformulations (Recall@5 = 0,81 pour les questions sémantiques).
3. **La fusion RRF à poids égaux fait moins bien que le meilleur composant, sur les deux jeux.** Sur les 40 questions, elle dégrade le dense sur 8 questions et l'améliore sur 3 (Recall@1). Ce n'est donc pas un gain automatique.
4. **Le rôle de la fusion est de produire un pool de candidats** qui réunit les bons résultats du dense et de BM25. **Le reranker** les reclasse ensuite. dense+bm25+rerank est la **seule configuration robuste sur les deux jeux** : Recall@5 de 0,938 et 1,000, meilleure MRR partout. Son coût est d'environ 18 s par requête sur une GTX 1650 Ti, qui n'a pas de tensor cores, et de 0,38 s sur une Tesla T4 (mesuré sur Kaggle).
5. **Les écarts entre configurations sont petits** : entre dense et +rerank, le gain en Recall@1 tient à 6 questions gagnées contre 4 perdues sur 40. Une question vaut 0,025 sur 40, et 0,045 sur 22.

**Échecs analysés** (détail dans `results/retrieval.md`) :
- **q39** (durée d'une mission d'intérim) : l'art. 500 écrit « au 2° dudit article » au lieu de « accroissement temporaire d'activité ». L'information n'est retrouvable qu'en suivant le renvoi vers l'art. 496 (voir [Limitations](#6-limitations)).
- **q31** (constitution d'un syndicat) : l'art. 415 n'est jamais dans le top 10.
- **q34** (seuil des délégués) : l'art. 430 est 2e en dense seul, mais disparaît du top 10 avec la fusion comme avec le reranking. BM25 privilégie les articles qui répètent « délégués des salariés » (437, 451…), et le reranker ne récupère pas un article qui n'est plus dans son pool de candidats.

### 4.4 Génération et ablations
Produit par `src/eval_rag.py` (fichier `results/ablations.md`). Les 144 réponses (48 questions × 3 configurations) ont été générées le 01/12/2026 sur Kaggle (Tesla T4) par `openai/gpt-oss-120b` via Groq, à température 0, avec k_context = 5. Elles sont conservées dans `results/generations/`.

| Métrique | dense | dense+BM25 | dense+BM25+reranker |
|---|---|---|---|
| Recall@5 du contexte fourni (40 questions) | **0.988** | 0.912 | 0.938 |
| MRR@5 du contexte fourni | 0.888 | 0.782 | **0.896** |
| Recall@5 sur les requêtes par mots-clés (22) | 0.523 | 0.705 | **1.000** |
| Précision des citations ¹ | 0.875 | 0.901 | **0.930** |
| Rappel des citations ¹ | 0.963 | 0.986 | **0.987** |
| Refus correct, hors périmètre (8) ↑ | **1.000** | **1.000** | **1.000** |
| Refus à tort, dans le périmètre (40) ↓ | **0.000** | 0.075 | 0.050 |
| RAGAS faithfulness / answer relevancy / context precision / context recall | *incomplet* | *incomplet* | *incomplet* |

RAGAS : le quota gratuit du juge Gemini a arrêté le jugement après 2 scores (n indiqué dans `results/ablations.md`) ; aucune valeur partielle n'est reportée ici.

¹ Calculées sur les réponses non refusées, par rapport aux articles attendus. Citer un article pertinent mais absent de la liste compte comme une erreur : ces valeurs sont donc des bornes basses.

**Lecture des résultats :**
- **Aucune réponse hors contexte.** Les 8 questions hors périmètre (pénal, fiscal, famille) sont refusées dans les 3 configurations, y compris les pièges lexicaux : le vol, l'ivresse et le mariage apparaissent bien dans le Code du travail, mais dans un autre contexte.
- **Les « refus à tort » sont des échecs de la recherche, pas de la génération.** Chaque fois que le système refuse une question du périmètre (q34, q35 et q39 pour dense+BM25 ; q34 et q39 avec le reranker), l'article attendu (430, 533 ou 500) **ne figurait pas** parmi les 5 articles fournis au modèle. Le générateur a refusé au lieu d'inventer une réponse sans source, ce qui est le comportement voulu. Il n'y a aucun refus à tort en dense seul, dont le Recall@5 atteint 0,988.
- **Une seule vraie erreur de génération** : pour q40 en dense seul, le modèle cite l'art. 14 (période d'essai en CDI) au lieu de l'art. 502 (période d'essai en intérim), alors que le 502 lui avait été fourni.
- **Le reranker donne les citations les plus précises** (0,930) et le meilleur classement du contexte (MRR@5 de 0,896). Le dense seul fournit le contexte le plus complet sur les questions en langage naturel, mais il échoue sur les requêtes par mots-clés (Recall@5 de 0,523).

**Coût et quotas, à prendre en compte pour reproduire l'évaluation :**
- Une évaluation complète consomme presque tout le quota gratuit quotidien de Groq, soit 200 000 jetons par jour pour `gpt-oss-120b`. Une deuxième exécution le même jour s'est arrêtée sur une erreur 429 « tokens per day ».
- Pour cette raison, le jugement RAGAS réutilise les générations enregistrées au lieu de les régénérer.
- Ces générations ont été produites avant la correction qui rend l'index HNSW déterministe (§ 6). Les contextes jugés sont ceux enregistrés avec chaque réponse, donc l'évaluation reste cohérente. Le retrieval de cette exécution donne les mêmes métriques globales que celles des §§ 4.1 et 4.2, à l'exception du Recall@5 sur les mots-clés pour dense+BM25.

**Constat qualitatif sur un test de bout en bout avec Qwen2.5-1.5B** (pas une mesure) :
- les questions hors périmètre ont bien été refusées, parfois grâce à G2 et non au modèle lui-même ;
- une réponse juste mais sans citation a été bloquée par G2 ;
- une réponse avec des citations valides contenait un **calcul inventé et faux**, et elle est passée. Les garde-fous vérifient les **sources**, pas l'**exactitude** : c'est la faithfulness RAGAS qui doit mesurer ce point.

---

## 5. Optimisation (phase 2)

Objectif : des réponses **beaucoup plus rapides**, sans perte de précision juridique. Méthode :
mesurer chaque étape, optimiser, comparer **origine** (`--preset baseline`) et **optimisée** sur
les **mêmes données**, plusieurs exécutions. Outil : `src/benchmark.py` (latence moyenne / p50 /
p95 par étape, qualité, jetons, quota). Résultats : `results/benchmarks/<label>/summary.md`.
Choix techniques détaillés : **[docs/CHOIX_TECHNIQUES.md](docs/CHOIX_TECHNIQUES.md)**.

<p>
<img src="results/figures/latence_recherche.svg" alt="Temps de recherche par étape, origine et optimisée" width="400">
<img src="results/figures/premier_mot.svg" alt="Délai avant le premier mot affiché" width="400">
<img src="results/figures/qualite.svg" alt="Qualité avant et après optimisation" width="400">
</p>

### 5.1 Où partait le temps
Sur T4, le **reranker** représentait 93 % de la recherche (367 ms sur 395). La génération Groq
prend 0,77 s en réalité, mais 7,8 s en évaluation : ≈ 7 s d'attente de quota gratuit (89 appels
sur 96 ont reçu un 429). Pour un utilisateur seul, la réponse prenait donc ≈ 1,2 s.

### 5.2 Latence (Tesla T4)

| Étape, ms par question (dense+BM25+reranker) | Origine | Optimisée |
|---|---|---|
| Encodage de la question | 21,5 | 23,1 |
| Recherche dense | 4,3 (HNSW) | **0,4** (exacte) |
| BM25 + fusion RRF | 2,5 | 2,7 |
| Reranker | 367 (30 candidats) | **195** (20 candidats) |
| **Total mesuré** (moyenne / p50 / p95) | 395 / 398 / 471 | **202 / 218 / 274** |

| Génération (48 questions) | Origine | Optimisée |
|---|---|---|
| Groq gpt-oss-120b, 1er mot affiché après la question | ≈ 1,23 s (réponse entière, n = 7) | **0,65 s** (p95 0,73, n = 6) |
| Qwen2.5-7B 4 bits, 1er mot affiché | 6,05 s | **1,55 s** (p95 1,84, n = 96) |

n est faible pour Groq : les appels qui ont attendu le quota gratuit sont exclus de cette mesure.

### 5.3 Qualité (mêmes données)

| | Origine | Optimisée |
|---|---|---|
| 40 questions : Recall@1 / Recall@5 / MRR@10 | 0,825 / 0,938 / 0,899 | 0,825 / **0,963** / 0,902 |
| 22 mots-clés : Recall@5 / MRR@10 | 1,000 / 1,000 | 1,000 / 1,000 |
| Groq : précision / rappel des citations | 0,917 / 0,987 | 0,906 / 0,987 |
| Groq : refus correct hors périmètre / refus à tort | 100 % / 5,0 % | 100 % (4 questions sur 8 mesurées, quota) / **2,5 %** |
| Qwen 7B : précision des citations / refus hors périmètre | 0,914 / 100 % | 0,877 / 100 % |

### 5.4 Précision des citations : stricte et élargie
Toutes les citations « hors liste » de gpt-oss-120b et Qwen 7B (27 paires question / article)
ont été lues : **aucune n'est inventée**, toutes sont dans le contexte et disent ce que la réponse
leur attribue ; la plupart sont pertinentes mais absentes de `articles_attendus`. La précision
**élargie** accepte en plus 12 de ces paires (15 refusées), selon une règle écrite
(`data/eval/citations_complementaires.json`). Groq : **0,906 stricte, 0,974 élargie**. La
stricte reste la référence ; l'annotation a été faite après observation des réponses. **L'objectif
de 0,93 n'est pas atteint en strict** (variation de ±0,02 d'une exécution à l'autre).

### 5.5 Compréhension de la question (arabe, fautes, questions multiples)

| Jeu (T4, avec reranker) | Sans | Avec |
|---|---|---|
| Fautes de frappe : R@5 / MRR | 0,963 / 0,863 | 0,963 / 0,863 |
| Fautes, **sans reranker** (BM25) : R@5 | 0,613 | **0,838** |
| Arabe : R@5 / MRR | 0,938 / 0,785 | 0,938 / 0,785 |
| Questions multiples : les 2 articles dans le top 5 | 50 % | **67 %** |
| 40 questions standard | 0,825 / 0,963 / 0,902 | identique |

En génération (Qwen 7B), les garde-fous tiennent en arabe et avec fautes : refus hors périmètre
100 %, précision des citations 0,968 en arabe. Qwen 7B refuse toutefois à tort 22,5 % des
questions arabes (refus du modèle lui-même) : pour l'arabe, utiliser Groq.

### 5.6 Fiabilité juridique renforcée
- **G4 activé dans l'app** (seuil 0,01) : rejoué sur toutes les réponses françaises enregistrées,
  0 question du périmètre bloquée sur 615, 102 hors périmètre sur 116 refusées sans appeler le
  LLM. Il bloque l'invention « TVA 15 % (article 201) » observée avec Qwen 1.5B.
- **Lecteur de citations** : « (article 496, 2°) » n'est plus lu comme les articles 496 et 2
  (16 refus à tort de Qwen 7B sur 934 corrigés ; aucune réponse Groq touchée).
- **Streaming** : le texte diffusé est un brouillon ; G1 à G5 s'appliquent au texte complet, qui
  remplace le brouillon (ou le remplace par un refus).

### 5.6 bis Vitesse des générateurs (Tesla T4, 48 questions, streaming)
Temps **vus par l'utilisateur**, hors attentes imposées par le quota gratuit (recherche incluse,
~0,25 s). Diagnostic local (GTX 1650 Ti) : la lenteur venait du **LLM local** (Qwen 1.5B en
bitsandbytes 4 bits : 1er mot 9–13 s, 3–8 jetons/s), pas de la recherche (~0,1 s + reranker).

| Générateur | Total moy. / p50 / p95 (s) | 1er fragment (s) | Jetons/s | Précision citations (stricte / élargie) | Refus hors périmètre | Refus à tort |
|---|---|---|---|---|---|---|
| Qwen 2.5-7B bitsandbytes 4 bits (**avant**) | 5,71 / 4,84 / 11,00 | 1,55 | 10 | 0,877 / 0,912 | 100 % | 5,0 % |
| Qwen 2.5-7B **GGUF q4_k_m** (llama.cpp) | **2,54 / 2,18 / 4,08** | 0,96 | 25 | 0,846 / 0,872 | 100 % | 2,5 % |
| Qwen 2.5-3B GGUF | 1,72 | 0,63 | 49 | 0,773 / 0,803 | 100 % | 17,5 % ❌ |
| Qwen 2.5-1.5B GGUF | 1,05 | 0,45 | 71 | 0,818 | 62,5 % ❌ | — |
| Groq gpt-oss-120b | ~0,9 | 0,65 | 251 | **0,906 / 0,974** | 100 % | 2,5 % |
| Groq gpt-oss-20b | ~0,7 | **0,58** | 334 | 0,838 / 0,919 | 100 % | 2,5 % |
| Gemini 3.8 Flash (17 questions seulement) | 23–33 | — | 1 | 1,000 (n=6) | — | 64,7 % ❌ |

Conclusions :
- **Recommandé : Groq gpt-oss-120b** — le plus fiable et ~1 s de bout en bout. gpt-oss-20b est
  à peine plus rapide (0,58 contre 0,65 s au 1er fragment) mais moins précis : proposé comme
  option dans les paramètres de l'app, pas par défaut.
- **Hors ligne : Qwen 7B en GGUF** (`--generator gguf`) — 2,2× plus rapide que la version
  bitsandbytes, même fiabilité sur les refus. Les modèles 3B et 1.5B sont plus rapides mais
  **rejetés** (refus à tort ou réponses hors sujet).
- **Gemini** (quota gratuit) : trop lent et trop instable pour un usage interactif.
- Ajouts côté app : cache des réponses vérifiées (question répétée : instantanée), plafond de
  400 jetons, streaming, barrière G4 (hors sujet refusé sans appeler le LLM). Le reranker reste
  à 512 jetons : 384 et 256 dégradent la qualité pour un gain ≤ 36 ms.
- Les totaux Groq mesurés en série (8 s) sont dominés par les attentes du quota gratuit
  (HTTP 429), pas par le modèle.

### 5.7 Fine-tuning : testé, non retenu (13/12/2026)
Encodeur et reranker entraînés sur Kaggle T4 avec ~2 400 questions synthétiques (Qwen2.5-7B),
comparés à l'origine sur tous les jeux d'évaluation, dont un jeu de questions familières écrit
avant l'entraînement. Le reranker entraîné améliore la robustesse (familier R@1 0,571 → 0,679,
arabe 0,675 → 0,750) mais fait baisser R@1 sur les questions (0,825 → 0,800), bloque à tort des
questions légitimes à la barrière G4 et laisse passer une question hors sujet de plus.
L'encodeur entraîné dégrade les mots-clés. Selon la règle fixée à l'avance, **les modèles
d'origine sont conservés**. Détails : `docs/CHOIX_TECHNIQUES.md` § 6, `results/benchmarks/train_*`.

### 5.8 Vérification du notebook final (Kaggle, 10/12 et 12/12/2026)
`notebook_kaggle_optimise.ipynb` s'est exécuté **de bout en bout** sur une Tesla T4 (statut
COMPLETE, version 14 du kernel, 12/12/2026) : 78 tests OK, jeux d'évaluation vérifiés, retrieval,
comparaison origine / optimisée, génération Groq, démonstration finale, rapports et graphiques
(`results/benchmarks/nb_*`, `results/figures_nb/`).
- **Qualité de recherche identique** aux mesures précédentes pour la version optimisée
  (R@1 / R@5 / MRR 0,825 / 0,963 / 0,902 ; robustesse inchangée) : les résultats sont
  reproductibles d'une session à l'autre. La recherche a été **re-mesurée** dans la session du
  12/12 (les chiffres ci-dessous en proviennent).
- **Latence de recherche** (dense+bm25+rerank, toutes requêtes × 3) : 442 → 280 ms en moyenne
  (−37 %). Le p95 est en revanche plus élevé côté optimisé (525 → 715 ms) : il est tiré par les
  jeux de robustesse (questions arabes plus longues, questions multiples recherchées 3 fois).
  Valeurs mesurées sur une autre instance T4 qu'en 5.2.
- **Génération Groq gpt-oss-120b (48 questions : 40 dans le périmètre, 8 hors sujet)** :

  | | origine (n = 48) | optimisée (n = 48) |
  |---|---|---|
  | Précision des citations, stricte | 0,925 | 0,902 |
  | Précision des citations, élargie | 0,982 | 0,957 |
  | Rappel des citations | 0,987 | 0,987 |
  | Refus correct hors sujet (8) | 1,000 | 1,000 |
  | Refus à tort dans le périmètre (40) | 0,050 | 0,025 |
  | 1er fragment affiché depuis la question, hors attentes de quota (moy. / p95) | non mesuré (pas de streaming) | 0,74 s / 1,06 s |

  Les 48 réponses de la version optimisée proviennent de **deux sessions** : 35 générées le
  10/12/2026 (arrêt par quota quotidien Groq), puis les 13 manquantes le 12/12/2026 par reprise
  automatique (`src/benchmark.py` ne régénère que les questions absentes ; les 35 premières
  réponses sont inchangées). Les attentes dues au quota par minute (HTTP 429, réessais
  automatiques) sont exclues des latences « hors attentes de quota ».
- **Démonstration finale** (`src/demo.py generation`) : aboutie (congé de maternité → art. 152,
  indemnité de licenciement → art. 53, TVA → refus).

---

### 5.9 Phase 3 : vérification du fond des réponses et mémoire GPU (14/12/2026)
Détails et limites : `docs/CHOIX_TECHNIQUES.md`, § 9 à 12. Mesures sur GTX 1650 Ti avec
Qwen2.5-1.5B, 40 + 8 questions et 11 cas signalés :

- **G6 (nouveau)** : chaque phrase de la réponse est confrontée au texte des articles fournis par
  un modèle NLI local. Les chiffres sont contrôlés un par un. Une phrase non soutenue est retirée ;
  une contradiction ou un chiffre sans source fait rejeter la réponse.
  - Refus sur questions couvertes : 3/40 → 11/40. Parmi les 11 : **7 réponses fausses**,
    auparavant affichées, et **4 vrais refus à tort**.
  - Hors sujet refusé : 7/8 → 8/8.
  - Citations : stricte 0,562 → 0,704, rappel 0,770 → 0,879.
- **Reranker** : lots de 4 sur les GPU de moins de 6 Go. Le P95 de la recherche passe de 35,5 s
  à 2,65 s ; la VRAM maximale de 3 931 à 3 691 Mio.
- **Latence totale** : P50 23,7 s → 25,2 s, P95 68,6 s → 71,4 s. G6 ajoute 4 à 5 s, la
  recherche en gagne 5 en moyenne ; la génération Qwen domine.
- **Périmètre** : jurisprudence → refus « hors corpus » ; divorce → « hors domaine » ; questions
  trop courtes → « précision requise ».
- **Lexique courant** (« enceinte », « viré », « patron ») : sans effet sur les jeux existants ;
  questions familières R@5 0,893 → 0,929.

## 6. Limitations

- **Les renvois entre articles ne sont pas suivis.** Le texte renvoie souvent ailleurs (« au 2° de l'article 496 », « conformément à l'article 532 »). Ni la recherche ni la génération ne suivent ces renvois. L'échec de la question q39 en est un exemple mesuré : l'art. 500 ne peut pas être compris sans l'art. 496. Une piste serait d'étendre le contexte aux articles cités par ceux qui ont été retrouvés.
- **La version du texte est figée** : c'est la version consolidée au 26 octobre 2011, la plus récente publiée en PDF français sur Adala au moment de la collecte. Les modifications postérieures éventuelles ne sont pas intégrées. Les textes d'application (décrets fixant par exemple la durée du préavis par catégorie, à laquelle l'art. 43 renvoie) ne sont pas dans le corpus : le système ne peut pas y répondre et doit refuser.
- **Pas de jurisprudence**, ni de doctrine, ni de conventions collectives. Le système dit ce que dit le texte, pas comment les tribunaux l'appliquent.
- **Multilingue : évalué en arabe standard seulement.** La version qui fait foi est en arabe ; le corpus est la traduction française. Les questions arabes (traduites par l'auteur) donnent R@5 = 0,938, mais R@1 = 0,675 seulement, et Qwen 7B y refuse à tort 22,5 % des questions. La darija n'a pas été testée. G4 n'est pas appliqué aux questions arabes.
- **Les jeux d'évaluation sont petits et rédigés par l'auteur du système** (40 + 8 questions, plus 22 requêtes). Même vérifiés automatiquement contre le corpus, ils reflètent la façon dont l'auteur formule les questions. Un écart d'une question vaut 0,025 : les différences plus petites que quelques questions sont du bruit.
- **Le juge RAGAS est un LLM** : il n'est pas strictement reproductible même à température 0, ses prompts sont en anglais pour un corpus en français, et il peut favoriser ses propres réponses s'il est aussi le générateur.
- **Les garde-fous contrôlent les sources ; G6 contrôle le fond, imparfaitement.** G6 (NLI local) bloque les phrases non soutenues par l'article et les chiffres sans source, mais le modèle NLI se trompe dans les deux sens et ne fait pas de déduction (« 23 h » dans la plage « 21 h – 6 h » : réponse juste, refusée). Son réglage a été fixé sur les questions d'évaluation, faute de jeu de validation séparé. G2 refuse toujours une réponse juste non citée, sauf si G6 peut lui attribuer son article.
- **Coût du reranking** : 195 ms sur T4, 3,3 s sur une GTX 1650 Ti (19 s en phase 1). **Seuil de G4** (0,01, activé dans l'app) : choisi sur les réponses aux questions d'évaluation, faute de jeu de validation séparé ; il est donc probablement optimiste.
- **Quota gratuit de Groq** : 200 000 jetons par jour et une limite par minute. Les mesures de génération Groq de la phase 2 portent sur peu de questions « sans attente de quota » (n = 6 à 11), et certaines exécutions se sont arrêtées avant la fin (indiqué dans chaque rapport).
- **Artefacts du texte source** : la numérotation de certaines énumérations est incohérente dans le texte extrait (par exemple les art. 39, 165, 425 et 533, où des sous-points apparaissent numérotés comme des points principaux). Le texte est conservé tel qu'extrait, sans correction manuelle. « loi 65-99 » ne figure dans le texte d'aucun article : cette requête ne peut donc pas être évaluée au niveau article, d'autant que l'en-tête ajouté à chaque chunk la rend non discriminante.

---

## 7. Reproductibilité
- **Versions épinglées** pour toutes les dépendances (`requirements.txt`), avec la justification des contraintes de compatibilité (langchain 0.3 pour RAGAS 0.2, langsmith et websockets pour Gradio). torch n'y figure pas, car Colab fournit le sien ; en local, utiliser `torch==2.5.1`.
- **Modèles épinglés par commit Hugging Face** :
  - BGE-m3 `5617a9f61b028005a4858fdac845db406aefb181` (enregistré dans `index/manifest.json`) ;
  - bge-reranker-v2-m3 `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.
- **Empreintes** : sha256 du PDF source (`91c67dd2…`, dans `articles.json`) et des chunks (dans `manifest.json`). `index.py --reuse-embeddings` refuse de réutiliser des embeddings calculés sur d'autres chunks.
- **Seed 42** partout ; décodage glouton ou température 0 ; recherche déterministe.
- **Évaluation mise en cache** : les générations et les scores RAGAS sont enregistrés question par question en JSONL. On peut donc rejouer le jugement ou le rapport sans régénérer, et reprendre après une interruption.
- **Tests** : 138 tests sans LLM (`python -m unittest discover -s tests`) : garde-fous et citations (`test_generate.py`), interface et streaming (`test_app.py`), optimisations, SSE et alinéas (`test_optim.py`), compréhension de la question et garde-fous arabes (`test_query_understanding.py`), métriques (`test_eval_rag.py`).
- **Benchmarks rejouables** : `--preset baseline` rejoue exactement la version d'origine ; recherche déterministe (3 exécutions identiques) ; `tools/replay_guards.py` rejoue les garde-fous sur les réponses enregistrées sans rien régénérer.

---

## 8. Structure du dépôt
```
├── app.py                      # interface Gradio (streaming, sources, historique, erreurs)
├── assets/app.css              # charte graphique de l'interface
├── notebook_kaggle_optimise.ipynb  # notebook final, phase 2 (tools/build_benchmark_notebook.py --plan livrable)
├── notebook_benchmark_kaggle.ipynb # notebooks de mesure de la phase 2 (autres plans)
├── notebook_colab.ipynb        # phase 1, Colab (généré par tools/build_notebook.py)
├── notebook_kaggle.ipynb       # phase 1, Kaggle
├── docs/CHOIX_TECHNIQUES.md    # choix techniques et mesures de la phase 2
├── dist/                       # archive à téléverser comme Dataset Kaggle (tools/package_kaggle.py)
├── requirements.txt            # versions épinglées
├── src/
│   ├── parse_code.py           # PDF -> articles.json (étape 1)
│   ├── validate_parse.py       # porte de qualité du parsing
│   ├── text_utils.py           # tokenisation BM25 partagée
│   ├── index.py                # chunks, ChromaDB, BM25 (étape 2)
│   ├── retrieve.py             # HybridRetriever (étape 3)
│   ├── verify_questions.py     # vérification des jeux d'évaluation contre le corpus
│   ├── eval_retrieval.py       # Recall@k, MRR (étape 4)
│   ├── query_understanding.py  # arabe, fautes, questions multiples (phase 2)
│   ├── generate.py             # générateurs + pipeline RAG + garde-fous (étape 5)
│   ├── eval_rag.py             # RAGAS + refus + ablations (étape 6)
│   ├── benchmark.py            # latence par étape + qualité, origine / optimisée (phase 2)
│   └── demo.py                 # démonstrations utilisées par les notebooks
├── data/
│   ├── raw/code-du-travail-fr.pdf
│   ├── processed/articles.json, validation_report.md
│   └── eval/questions.json, keyword_queries.json, citations_complementaires.json, robustesse/
├── index/                      # chunks.jsonl, chroma/, bm25.pkl, embeddings.npy, manifest.json
├── results/                    # retrieval*, generations/, ragas/, ablations.md, benchmarks/, figures/
├── tests/                      # 73 tests
└── tools/                      # notebooks, package_kaggle, make_charts, make_robustness_sets, replay_guards
```

*Ce projet est fourni à des fins pédagogiques et d'information. Il ne constitue pas un conseil juridique.*
