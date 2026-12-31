# Phase 2 — optimisation : choix techniques et mesures

Ce document explique **pourquoi** chaque changement de la phase d'optimisation a été fait,
**ce qu'il a coûté ou rapporté** (mesuré), et ce qui a été **écarté**. Tous les chiffres viennent
des fichiers `results/benchmarks/<label>/summary.{md,json}` ; aucun n'est estimé.

- Matériel de référence : **Tesla T4** (Kaggle), Python 3.10, torch 2.5.1, versions de
  `requirements.txt`. Mesures locales complémentaires : GTX 1650 Ti (4 Go, sans tensor cores).
- Données de test **identiques** pour toutes les versions : 40 questions + 8 hors périmètre
  (`data/eval/questions.json`), 22 requêtes par mots-clés (`data/eval/keyword_queries.json`),
  et trois jeux de robustesse dérivés (`data/eval/robustesse/`).
- Versions comparées : **origine** (`--preset baseline`, rejoue exactement la version initiale)
  et **optimisée** (configuration par défaut). Recherche : 3 exécutions ; génération : 1 à 2.

---

## 1. Où partait le temps (étape 2, version d'origine, T4)

| Étape (par question) | Temps | Commentaire |
|---|---|---|
| Encodage de la question (bge-m3) | 21 ms | |
| Recherche dense (Chroma HNSW) + BM25 + RRF | 7 ms | |
| **Reranker** (bge-reranker-v2-m3, 30 candidats) | **367 ms** | **93 % de la recherche** |
| Génération Groq, temps réel | 0,77 s | dont 0,53 s côté serveur Groq |
| Génération Groq, temps mesuré en évaluation | 7,8 s | **≈ 7 s d'attente de quota** (89 appels sur 96 ont reçu un 429) |

**Conclusion du diagnostic** : pour un utilisateur seul, la réponse prenait ≈ 1,2 s
(0,46 s de recherche + 0,77 s de génération), pas 8 s : l'ancien « 8 s par question » mesurait la
cadence d'une évaluation en série sous quota gratuit. Les seuls leviers qui dépendent du projet
sont **le reranker** et **l'affichage** (attendre la réponse complète). Sur la GTX 1650 Ti, le
reranker prenait **19 s** par question : c'était le problème principal en local.

Le prompt n'était pas en cause : ≈ 1 200 jetons en entrée, 146 en sortie (dont 33 de réflexion).

---

## 2. Recherche et reranking

| Changement | Pourquoi | Effet mesuré |
|---|---|---|
| **Recherche dense exacte** (produit scalaire sur les 604 vecteurs, `np.einsum`) au lieu de HNSW | HNSW donnait des résultats **différents d'une exécution à l'autre** (ligne dense+bm25 : 0,659 ou 0,705 sur les mots-clés) ; 604 vecteurs ne justifient pas un index approché | 4,3 → **0,4 ms** ; résultats identiques sur 3 exécutions, en local comme sur T4 |
| `einsum(..., optimize=False)` plutôt que `vecs @ q` | la BLAS multithread, mise en route pour une seule requête, faisait passer l'encodage de 20 à 52 ms | supprimé (21 ms) |
| **Pool du reranker : 20 candidats** au lieu de 30 | balayage k = 10 / 15 / 20 / 30 ; 20 est la plus petite valeur qui ne dégrade **aucune** métrique sur aucun des deux jeux | reranker 367 → **195 ms** |
| **Tri des candidats par longueur** avant le reranker | lots plus homogènes, moins de remplissage | inclus dans le gain ci-dessus |
| **Précision du reranker selon le GPU** : fp16 si le GPU a des tensor cores, fp32 sinon (Pascal, GTX 16xx) | le fp16 sans tensor cores est émulé et lent | GTX 1650 Ti : **19 s → 3,3 s** par question |
| **Encodage de la question sur CPU** si le GPU a < 6 Go | évite la saturation de la mémoire GPU (3,7 → 2,6 Go), qui faisait monter certaines requêtes à 37 s | local seulement |
| **Voie directe « article N »** : si la requête n'est qu'une référence d'article, on renvoie l'article sans reranking | requête exacte, aucune ambiguïté à classer | ≈ 0 ms pour ces requêtes ; dense seul sur les mots-clés : R@5 0,523 → 0,795 |
| **Cache LRU** des recherches (app uniquement, désactivé en benchmark) | questions répétées | 0 ms sur une question répétée |

**Bilan recherche (T4, dense+BM25+reranker)** : **395 → 202 ms** (−49 %), p95 471 → 274 ms.
Qualité : R@1 0,825 → 0,825 ; R@5 0,938 → **0,963** ; MRR 0,899 → 0,902 ; mots-clés R@5 1,000 → 1,000.

**Limite** : `k_rerank = 20` a été choisi sur les jeux d'évaluation eux-mêmes, faute de jeu de
validation séparé.

---

## 3. Génération

| Changement | Effet mesuré |
|---|---|
| **Streaming** (Groq SSE et Qwen `TextIteratorStreamer`) avec mesure du délai avant le 1er fragment | Groq : **1er mot affiché 0,65 s** après la question (p95 0,73) au lieu d'attendre la réponse entière (≈ 1,2 s) ; Qwen 7B : 1,55 s au lieu de 6,05 s |
| **Garde-fous appliqués au texte complet** : le flux est présenté comme un *brouillon*, puis remplacé par la réponse vérifiée ou par un refus | aucun contrôle contourné (testé : un brouillon non sourcé se termine en refus) |
| Décodage SSE en **UTF-8** (et non Latin-1, défaut de `requests`) | corrige un bug qui faisait **22,5 % de refus à tort** en streaming (« article » mal décodé) ; 2,5 % après correction |

**Comparaison des générateurs (T4, 48 questions)** :

| Générateur | Génération réelle | 1er mot | Précision citations (stricte) | Refus hors périmètre | Verdict |
|---|---|---|---|---|---|
| **gpt-oss-120b (Groq)** | 0,67–0,77 s | **0,65 s** | 0,906–0,917 | 100 % | **recommandé** |
| Qwen2.5-7B 4 bits (local) | 5,4 s | 1,55 s | 0,877–0,914 | 100 % | fiable, lent (≈ 10 jetons/s avec bitsandbytes) |
| Qwen2.5-3B 4 bits (local) | — | — | 0,801 | 87,5 % | **écarté** : accepte des questions hors sujet |
| Qwen2.5-1.5B 4 bits (local) | 7,9 s | — | 0,583 | 62,5 % | **déconseillé** : invente (« TVA 15 % (article 201) ») |

**Écarté** : réduire le contexte ou le prompt (≈ 1 200 jetons, gain négligeable face à 0,53 s
de génération serveur) ; reformulation de la question ou multi-requêtes par LLM (un appel LLM
de plus avant la recherche, 0,5 à 7 s, alors que le Recall@5 est déjà de 0,96 à 1,0).

---

## 4. Compréhension de la question (sans LLM)

| Fonction | Méthode | Effet mesuré (T4, avec reranker) |
|---|---|---|
| **Arabe** | détection par proportion de lettres arabes ; BM25 désactivé (corpus français) ; recherche dense et reranker multilingues ; réponse rédigée en arabe, citations « (article N) » | R@5 = 0,938 (identique au français reformulé) ; R@1 0,675 |
| **Fautes de frappe** | Damerau-Levenshtein sur le vocabulaire du Code, garde-fous sur les racines et les terminaisons, restauration des accents | neutre avec reranker (R@5 0,963) ; **utile sans** : BM25 R@5 0,613 → 0,838 |
| **Questions multiples** | découpage après « ? », recherche de la question entière + de chaque demande, entrelacement | les deux articles dans le top 5 : **50 % → 67 %** ; R@5 0,764 → 0,847 ; coût ×3 sur ces questions seulement |
| « article 53 » | voie directe (section 2) | R@5 = 1,0 |

Coût : < 1 ms en général, 7 ms quand une correction est faite. **0 question propre modifiée**
par le correcteur (contrôle sur les 40 + 8 + 22 + arabe).

**Garde-fous adaptés à l'arabe** : G5 comptait seulement les lettres latines (il aurait refusé
toute réponse arabe) ; les citations « المادة 53 » et les refus implicites arabes sont reconnus.

**Génération sur les jeux de robustesse (Qwen 7B, 48 questions)** : refus hors périmètre 100 %
en arabe et avec fautes ; précision des citations 0,968 (arabe) et 0,917 (fautes). En arabe,
Qwen 7B refuse à tort 22,5 % des questions (refus du modèle lui-même, article présent dans le
contexte) : pour l'arabe, utiliser Groq (0 refus à tort sur les 11 questions mesurées avant
l'épuisement du quota).

**Limites** : traduction arabe faite par l'auteur ; fautes générées automatiquement (graine 42) ;
deux réglages du correcteur (mots « entrer », « encourt », règle du « é » final) ajoutés après
avoir observé des corrections à tort sur les questions d'évaluation.

---

## 5. Fiabilité juridique

| Changement | Pourquoi | Effet mesuré |
|---|---|---|
| **G4 activé dans l'app** (seuil 0,01 sur le score du reranker), refus sans appeler le LLM | Qwen 1.5B a répondu « TVA 15 % (article 201) » : citation d'un article du contexte, G3 ne pouvait rien voir | rejoué sur les réponses enregistrées : **0 / 615** question du périmètre bloquée, **102 / 116** hors périmètre refusées d'office ; TVA refusée en 2,8 s au lieu de 18 s |
| G4 **non appliqué à l'arabe** | score croisé arabe → français ≈ 0,002 même pour les bonnes réponses | — |
| Lecteur de citations : « (article 496, 2°) » n'est plus lu comme « articles 496 et 2 » | G3 refusait des réponses sourcées | rejoué : 16 refus à tort sur 934 deviennent des réponses (tous Qwen 7B), 0 réponse Groq touchée |
| **Précision des citations « élargie »**, à côté de la stricte | les 27 citations « hors liste » observées sont toutes réelles et dans le contexte ; la plupart sont pertinentes mais absentes de `articles_attendus` | Groq : 0,906 stricte → **0,974** élargie |

La précision **stricte** reste la référence. L'annotation des articles complémentaires
(`data/eval/citations_complementaires.json`, 12 acceptés, 15 refusés, chacun justifié) a été
faite **après** observation des réponses : biais possible en faveur du système. Objectif de la
mission (≥ 0,93) : **non atteint en strict** (0,906, variation ±0,02 d'une exécution à l'autre),
atteint en élargi.

---

## 6. Fine-tuning de la recherche : réalisé, non retenu

**Objectif mesurable** : mieux comprendre les questions familières (« premier salaire jeune
diplômé ») sans rien dégrader. Exécution Kaggle T4, version 16 du kernel, 13/12/2026.

**Protocole**
- Données : questions synthétiques écrites par Qwen2.5-7B (GGUF) sur les 604 passages,
  2 formelles + 2 familières par passage ; toute question trop proche d'une question
  d'évaluation est supprimée ; 10 % des passages réservés à la validation. Corpus inchangé.
- Encodeur bge-m3 : CachedMultipleNegativesRankingLoss, négatifs difficiles tirés du système
  d'origine, couches de mots figées. Reranker bge-reranker-v2-m3 : CrossEncoder.fit, mêmes négatifs.
- Jeu de test écrit **avant** l'entraînement : `data/eval/robustesse/questions_familieres.json`
  (28 questions + 6 hors sujet), en plus des jeux existants, inchangés.
- Règle fixée à l'avance : ne garder un modèle que s'il ne dégrade **aucun** jeu.

**Résultats** (pipeline complet dense+BM25+rerank, `results/benchmarks/train_*`)

| Jeu (R@1 / R@5 / MRR) | origine | encodeur entraîné | reranker entraîné | les deux |
|---|---|---|---|---|
| questions | 0,825 / 0,963 / 0,902 | 0,825 / 0,938 / 0,899 | 0,800 / 0,975 / 0,900 | 0,775 / 0,963 / 0,887 |
| mots-clés | 0,932 / 1,000 / 1,000 | 0,886 / 0,955 / 0,955 | 0,932 / 1,000 / 1,000 | 0,841 / 0,955 / 0,932 |
| fautes | 0,762 / 0,963 / 0,863 | 0,762 / 0,938 / 0,862 | 0,800 / 0,975 / 0,900 | 0,750 / 0,963 / 0,875 |
| arabe | 0,675 / 0,938 / 0,785 | 0,675 / 0,938 / 0,784 | 0,750 / 0,988 / 0,867 | 0,750 / 0,988 / 0,863 |
| familier | 0,571 / 0,881 / 0,740 | 0,571 / 0,881 / 0,749 | 0,679 / 0,964 / 0,827 | 0,679 / 0,946 / 0,827 |
| multi, complet@5 | 0,667 | 0,667 | 0,833 | 0,917 |

Barrière G4 (seuil 0,01) — questions légitimes bloquées à tort / hors sujet laissées passer :

| | origine | reranker entraîné |
|---|---|---|
| questions | 0 / 40 | 1 / 40 (q39) |
| fautes | 0 / 40 | 2 / 40 |
| multi | 0 / 12 | 1 / 12 |
| familier hors sujet laissées passer | 1 / 6 | 2 / 6 (« comment on divorce au maroc ? ») |

**Décision : modèles d'origine conservés.**
- L'encodeur entraîné et la combinaison des deux dégradent les mots-clés et les questions.
- Le reranker entraîné progresse nettement en robustesse (familier R@1 +0,11, arabe +0,075,
  multi complet +0,17), mais perd q01 et q26 au rang 1, bloque à tort des questions légitimes
  et laisse passer une question hors sujet de plus. Aucun seuil G4 ne corrige les deux à la fois.
- « premier salaire jeune diplômé » reste sous le seuil (0,0038 → 0,0032) : l'entraînement
  n'a pas réglé le cas qui l'a motivé ; l'affichage « Articles proches à consulter » reste la
  réponse adaptée.

Piste si l'on veut reprendre : réentraîner le reranker avec des questions hors sujet comme
négatifs explicites, pour que ses scores restent bas sur ce qui n'est pas du droit du travail.

---

## 7. Interface Gradio

Streaming avec brouillon signalé ; temps affichés (recherche, 1er mot, total) ; langue, fautes
corrigées et découpage affichés ; texte intégral des articles cités ; historique de session
(20 entrées) ; erreurs expliquées (clé absente ou refusée, quota, réseau, mémoire GPU) ;
avertissement automatique sur GPU < 6 Go ; affichage de droite à gauche pour les réponses en arabe.

---

## 8. Reproduire

```powershell
.\.venv\Scripts\python.exe src\benchmark.py retrieval --label origine --preset baseline --runs 3 --robustness
.\.venv\Scripts\python.exe src\benchmark.py retrieval --label optimise --runs 3 --robustness
.\.venv\Scripts\python.exe src\benchmark.py generation --label optimise --generator groq --runs 1 --stream
.\.venv\Scripts\python.exe src\benchmark.py report --label optimise
.\.venv\Scripts\python.exe tools\make_charts.py --before origine --after optimise
```

Ou, sur Kaggle, le notebook `notebook_kaggle_optimise.ipynb` (tout, dans l'ordre).

---

# Phase 3 — corrections critiques (13/12/2026)

Point de départ : le test manuel de l'app (15 questions, Qwen2.5-1.5B en local, GTX 1650 Ti 4 Go)
a montré quatre problèmes. (1) Des refus à tort sur des questions simples, alors que les bons
articles étaient fournis. (2) Une explication inventée (« le congé annuel sert à compenser les
absences ») accompagnée d'une citation réelle, qui passait G1 à G5. (3) Des pics de reranking de
30 à 40 s. (4) Une saisie d'une lettre envoyée au modèle. Version précédente conservée dans
`backups/avant_verification_2026-12-13/` ; `--no-verify` désactive G6.

## 9. G6 — vérification du fond des réponses (`src/verify_claims.py`)

G1 à G5 contrôlent la *forme* : la réponse cite-t-elle des articles réels, présents dans le
contexte ? Ils ne vérifient pas que l'article cité dit ce que la phrase lui fait dire. G6 le fait,
localement, sans appel externe.

| Étape | Ce qui est fait |
|---|---|
| A. Décomposition | phrases et puces ; une puce hérite de sa phrase d'introduction ; répétitions retirées ; les reprises de la question (« … ? ») et les phrases sur le « CONTEXTE » ne sont pas des affirmations |
| B. Passages candidats | fenêtres de 1 à 2 phrases de chaque article fourni (+ un passage par élément de liste, avec son titre : « Mariage : du salarié : quatre jours ») ; 5 passages par recouvrement lexical + le meilleur passage de chaque article cité |
| C. Chiffres | chaque valeur (durées, %, montants, âges, écrits en chiffres ou en lettres, « un jour et demi ») doit figurer dans un article fourni ; seules les équivalences exactes sont admises (semaine = 7 jours, an = 12 mois, heure = 60 min) ; les valeurs posées dans la question (« un salarié de 17 ans ») ne sont pas des valeurs juridiques à sourcer |
| D. Sens | NLI multilingue `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (révision `b5113eb3`), sur CPU, une passe groupée ; les formules d'attribution (« selon l'article 14 du Code du travail ») sont retirées de l'hypothèse |
| E. Décision | *vérifiée* : implication ≥ 0,8, ou ≥ 0,5 pour une reprise quasi littérale (≥ 90 % des mots pleins dans le passage), et aucune contradiction ≥ 0,5 sur les passages proches. *Contredite* : contradiction ≥ 0,7 et implication < 0,2 → **réponse rejetée**. *Chiffre sans source* → **réponse rejetée**. Sinon *non justifiée* → phrase **retirée**. Aucune phrase vérifiée → refus. |

La réponse affichée est reconstruite à partir des seules phrases vérifiées. Chacune porte
l'article qui la soutient : la citation est ajoutée si elle manquait, corrigée si le modèle avait
cité un autre article. Une note signale une réponse partielle. G2 et G5 s'appliquent ensuite au
texte reconstruit.

**Pourquoi un NLI local plutôt qu'un second appel LLM.** Un modèle de 279 M paramètres traite
toutes les paires d'une réponse en une passe, sans quota ni réseau. Un second appel à
gpt-oss-120b doublerait les appels et le risque de quota. Sur le CPU de la machine de test, G6
prend environ 1 à 4 s par réponse (mesures ci-dessous).

**Calibrage, et ses limites.** Le premier réglage (implication ≥ 0,5) a été mesuré de bout en
bout sur les 40 + 8 questions d'évaluation et les 11 cas signalés. Il refusait à tort trop de
bonnes réponses (« trois mois selon l'article 14 du CONTEXTE » : implication 0,455 à cause de la
formule d'attribution). Il laissait aussi passer la phrase inventée sur le congé annuel dès
qu'elle était seule (implication 0,69 face à l'article 235). Le réglage actuel (attributions
retirées, seuil 0,8, exception pour les citations littérales, passages de liste, valeurs de la
question) a été choisi **en regardant ces mêmes réponses** : il n'existe pas de jeu de validation
séparé. Les chiffres « après » sont donc probablement optimistes. Ils viennent toutefois d'une
nouvelle exécution complète, pas d'un rejeu. Limites connues : le NLI ne fait pas de déduction
(« 23 h est dans la plage 21 h – 6 h » : réponse juste, refusée) et se trompe parfois dans les
deux sens. G6 réduit le risque d'invention ; il ne le supprime pas.

## 10. Mémoire GPU et reranker (GTX 1650 Ti, 4 Go)

À vide, Qwen 1.5B en 4 bits (≈ 1 100 Mio), le reranker en fp32 et le contexte CUDA occupent
≈ 3,9 Go. Avec des lots de 16 paires, le pic d'activations du reranker dépasse la mémoire
dédiée : Windows déborde alors sur la mémoire partagée (RAM via PCIe), et le reranking passe de
2 s à 30 à 40 s. Mesures (17 requêtes, génération Qwen entre deux requêtes, `tools/bench_rerank_vram.py` ; A à C dans `results/benchmarks/gpu_rerank/`, D à G relevés dans le journal de la session, fichiers non conservés) :

| Configuration | moyenne | P50 | P95 | max |
|---|---|---|---|---|
| A. GPU, lots de 16, 512 jetons (avant) | 7,79 s | 2,00 s | 29,43 s | 41,43 s |
| **B. GPU, lots de 4 (retenu)** | **1,64 s** | **1,67 s** | **2,04 s** | **2,19 s** |
| C. GPU, lots de 16, 384 jetons | 8,08 s | — | 34,44 s | — |
| D. CPU | 19,22 s | — | 24,98 s | — |
| E. GPU, lots de 16 + libération du cache après génération | 1,97 s | — | 2,40 s | 3,40 s |
| F. GPU, sans Qwen chargé | 2,00 s | — | 2,39 s | — |
| G. CPU, sans Qwen chargé | 11,87 s | — | — | — |

Retenu : **lots de 4 sur les GPU de moins de 6 Go** (`SMALL_GPU_RERANK_BATCH`), plus
`torch.cuda.empty_cache()` après chaque génération locale. Le CPU est 6 à 10 fois plus lent : il
n'est pas retenu. Raccourcir les séquences ne suffit pas (C). Les résultats de recherche sont
identiques dans toutes les configurations. `RAG_RERANK_DEVICE=cpu|cuda` force un choix.

## 11. Périmètre des questions et générateur

- **Quatre cas distincts** au lieu d'un refus unique :
  - *couverte* → réponse ;
  - *hors corpus* : jurisprudence ou doctrine, absentes du texte, refus G0 sans appel au modèle ;
  - *hors domaine* : aucun mot du droit du travail, et score du reranker sous le seuil (« divorce ») ;
  - *précision requise* : deux mots pleins au plus, sans numéro d'article ;
  - les autres refus G4 gardent le motif *score de recherche*.
  - « article 53 » n'est jamais refusé pour sa longueur. Les saisies de moins de 3 lettres ou chiffres restent bloquées avant toute recherche.
- **Lexique du langage courant** (`LEGAL_SYNONYMS`, BM25 seulement) : « enceinte » → grossesse,
  maternité ; « viré » → licenciement ; « patron » → employeur ; « SMIG » → salaire minimum
  légal. Sans lui, l'article 152 (congé de maternité) n'était pas dans les 20 premiers candidats
  pour « je suis enceinte combien de temps de congé ».
- **Groq d'abord, local en secours** (`--generator auto`, par défaut). La clé est lue dans `.env`
  à chaque question : une nouvelle clé est prise en compte sans redémarrage. Elle est validée par
  un appel à `/models` et n'est jamais affichée ni journalisée. Clé absente, invalide ou quota
  épuisé : bascule sur le modèle local (Qwen 1.5B, chargé seulement à ce moment-là), signalée
  sous la réponse. Les deux flux ne sont jamais mélangés. Le prompt n'a pas été modifié : sans clé
  valide, aucun changement n'aurait pu être mesuré sur gpt-oss-120b.

## 12. Mesures avant / après (14/12/2026, GTX 1650 Ti, Qwen2.5-1.5B 4 bits)

Même machine, même générateur, mêmes questions : 40 questions couvertes + 8 hors sujet
(`data/eval/questions.json`) et les 11 cas signalés au test manuel
(`data/eval/robustesse/cas_signales.json`). « Avant » = code de `backups/` (sans G6, sans lexique,
lots de 16). « Après » = code actuel. Commandes :
`python tools/bench_e2e.py --label avant --src <copie de backups> --no-verify --no-synonyms`, puis
`python tools/bench_e2e.py --label apres` ; résultats dans `results/benchmarks/e2e_avant/` et
`e2e_apres/`. Le premier passage « après », avec le réglage G6 initial, est conservé dans
`e2e_apres_g6v1/`.

| Indicateur (40 + 8 questions) | Avant | Après |
|---|---|---|
| Refus sur questions couvertes | 3 / 40 (7,5 %) | 11 / 40 (27,5 %), dont **7 réponses fausses bloquées** et **4 vrais refus à tort** |
| Réponses fausses affichées, parmi ces 11 questions (relecture manuelle) | 7 affichées sur 7 | 0 |
| Refus corrects hors sujet | 7 / 8 | **8 / 8** |
| Précision des citations, stricte (élargie) | 0,562 (0,562), n = 37 | **0,704 (0,750)**, n = 29 |
| Rappel des citations | 0,770 | 0,879 |
| Affirmations affichées non soutenues (instrument NLI, identique pour les deux) | 62 / 114 (54 %), dans 31 réponses sur 43 | 0 / 62 (instrument circulaire, voir plus bas) |
| Recall@5 du contexte fourni | 0,963 | 0,963 |
| Recherche : moyenne / P50 / P95 | 7,20 / 2,54 / **35,5 s** | 2,23 / 2,26 / **2,65 s** |
| dont reranking : moyenne / P50 / P95 | 7,09 / 2,29 / 35,1 s | 2,04 / 2,01 / 2,43 s |
| Génération : moyenne / P50 / P95 | 23,3 / 20,7 / 54,8 s | 22,0 / 20,3 / 55,6 s |
| Vérification G6 : moyenne / P50 / P95 | — | 5,0 / 4,3 / 11,6 s (CPU) |
| Latence totale : moyenne / P50 / P95 | 30,5 / 23,7 / 68,6 s | 28,3 / 25,2 / 71,4 s |
| VRAM maximale (nvidia-smi) | 3 931 Mio | 3 691 Mio |

**Les 11 refus « après », relus un par un** (réponse brute de Qwen) :
- **7 réponses fausses**, toutes affichées « avant » :
  - q12 : calcul de l'indemnité faux ;
  - q21 : « 26 jours de congé par mois » ;
  - q30 : « il faut avoir plus de 18 ans » ;
  - q35 : « l'inspecteur doit obtenir l'autorisation des habitants » ;
  - q40 : « trois mois d'essai pour un intérimaire » ;
  - q38 et q06 : contenu confus.
- **4 vrais refus à tort** :
  - q18 (+50 % à 23 h) : demande une déduction que le NLI ne fait pas ;
  - q26 (mariage : 4 jours) : implication 0,75, sous le seuil ;
  - q29 (mineurs dans les mines) : une phrase jugée contradictoire ;
  - q05 : juste sur le fond, mais citait l'article 51 au lieu du 33.

**Relecture des 35 réponses affichées « après »** :
- aucun chiffre faux ni aucune règle inventée relevés ;
- une phrase confuse (s08 : « ces violations sont considérées comme des fautes graves ») ;
- plusieurs réponses incomplètes ou à côté de la question :
  - q24 : le congé de maternité sans les 14 semaines ;
  - q34 : le seuil de 10 salariés manque ;
  - q36 : parle de la fermeture d'établissement, pas du délai de mise en demeure ;
  - s06 : la question arabe reçoit des informations voisines, en français.

G6 empêche une réponse fausse d'être affichée. Il ne rend pas une réponse complète.

**Cas signalés (s01 à s11).** Durée légale, licenciement abusif et « je suis enceinte » sont
maintenant répondus et sourcés. Les deux premiers étaient refusés ; le troisième n'avait pas
l'article 152 dans son contexte. L'explication inventée sur le congé annuel n'est plus affichée.
« Divorce » est refusé comme hors domaine. « Jurisprudence » est refusé comme hors corpus, alors
qu'il était répondu avant. « Article 53 » est répondu, mais de façon vague. Le préavis et
l'indemnité (s04) restent refusés : Qwen cite des articles absents du contexte.

**Ce que ces chiffres ne disent pas.**
- *Instrument circulaire* : le compteur d'affirmations non soutenues utilise le même modèle NLI
  que G6. « 0 » après signifie seulement que G6 a filtré ce qu'il sait détecter. C'est pourquoi
  les réponses ont aussi été relues à la main.
- *Calibrage sur les données d'évaluation* : le réglage de G6 a été fixé après avoir regardé ces
  mêmes réponses (§ 9).
- *Petits effectifs* : une question = 2,5 points.
- *Latence* : la vitesse dépend surtout du modèle local sur cette carte. La recherche gagne 5 s en
  moyenne et 33 s au P95. G6 ajoute 4 à 5 s. La latence totale P95 ne baisse donc pas.

**Recherche, lexique activé ou non** (`src/benchmark.py retrieval --robustness`, labels `syn_off`
et `syn_on`) :
- Identique sur les questions (R@1 0,85, R@5 0,975), les mots-clés (1,0), l'arabe (R@5 0,95),
  les fautes (R@5 0,975) et les questions multiples (R@5 1,0).
- Questions familières : R@5 0,893 → 0,929, MRR 0,740 → 0,749. Ce jeu a été écrit par l'auteur
  des corrections.

**Groq.** La clé actuelle de `.env` est invalide : gpt-oss-120b n'a pas pu être mesuré avec G6. Les
mesures précédentes de Groq (§ 3, réponses en 1 à 2 s, citations 0,906 / 0,974) laissent
attendre beaucoup moins de refus à tort que Qwen 1.5B. G6 ajoute 1 à 5 s sur CPU.
