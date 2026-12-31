# Benchmark — `qu_gen_fautes`

Généré par `src/benchmark.py report` le 2026-12-10T12:37:02+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [1] · nouveaux essais sur quota : 3

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.28 | 0.28 | 0.28 | 0.28 |
| reranker seul | 0.24 | 0.24 | 0.24 | 0.24 |
| génération | 152.45 | 152.45 | 152.45 | 152.45 |
| génération hors attentes de quota | — | — | — | — |
| **total** | 152.74 | 152.74 | 152.74 | 152.74 |
| 1er fragment affiché, depuis le début de la génération | 152.25 | 152.25 | 152.25 | 152.25 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1280 | 1280 | 1280 |
| sortie (dont réflexion) | 116 | 116 | 116 |
| dont réflexion | 23 | 23 | 23 |

Temps côté serveur Groq : 0.64 s en moyenne (dont file d'attente 0.22 s) ; le reste est le réseau.

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 1.000 |
| Précision des citations, élargie (articles complémentaires annotés) | 1.000 |
| Rappel des citations | 1.000 |
| Refus correct, hors périmètre (8) | — |
| Refus à tort, dans le périmètre (40) | 0.000 |
| Recall@5 du contexte fourni | 1.000 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.30 | 0.29 | 0.33 | 0.65 |
| reranker seul | 0.26 | 0.25 | 0.29 | 0.56 |
| génération | 5.20 | 4.91 | 7.91 | 17.76 |
| génération hors attentes de quota | 5.20 | 4.91 | 7.91 | 17.76 |
| **total** | 5.49 | 5.19 | 8.18 | 18.04 |
| 1er fragment affiché, depuis le début de la génération | 1.47 | 1.43 | 1.73 | 2.68 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.76 | 1.70 | 2.08 | 2.96 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1300 | 1254 | 1636 |
| sortie (dont réflexion) | 54 | 48 | 92 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 10 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.917 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.944 |
| Rappel des citations | 0.958 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.100 |
| Recall@5 du contexte fourni | 0.963 |

