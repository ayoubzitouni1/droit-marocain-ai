# Ablations — dense / dense+BM25 / dense+BM25+reranker

Généré le 2026-12-10T12:37:49+00:00 par `src/eval_rag.py report`. Tous les chiffres proviennent des fichiers `results/generations/*.jsonl` et `results/ragas/*.jsonl` ; aucun n'est estimé.

- Générateur : groq:openai/gpt-oss-120b (température 0, seed 42), k_context = 5
- Juge RAGAS : gemini:gemini-3.8-flash (température 0)
- Questions : 40 dans le périmètre, 8 hors périmètre

| Métrique | dense | dense+bm25 | dense+bm25+rerank |
|---|---|---|---|
| Recall@5 — contexte fourni (40 questions) | 0.988 | 0.912 | 0.938 |
| MRR@5 — contexte fourni | 0.888 | 0.782 | 0.896 |
| Recall@5 — requêtes mots-clés (22, eval_retrieval) | 0.523 | 0.659 | 1.000 |
| RAGAS faithfulness ¹ | 1.000 | — | — |
| RAGAS answer relevancy | — | — | — |
| RAGAS context precision | — | — | — |
| RAGAS context recall | — | — | — |
| Précision des citations ² | 0.875 | 0.901 | 0.930 |
| Précision des citations, élargie ³ | 0.963 | 0.950 | 1.000 |
| Rappel des citations ² | 0.963 | 0.986 | 0.987 |
| Refus correct — hors périmètre (8) ↑ | 1.000 | 1.000 | 1.000 |
| Refus à tort — dans le périmètre (40) ↓ | 0.000 | 0.075 | 0.050 |
| Latence moyenne (s/question) | 8.3 | 8.4 | 8.1 |

¹ calculée sur les réponses non refusées ; n par configuration : dense = 2, dense+bm25 = 0, dense+bm25+rerank = 0.
² sur les réponses non refusées, par rapport aux articles attendus du jeu d'évaluation ; une citation d'un article pertinent mais non listé compte comme erreur (borne basse).
³ comme ², en acceptant aussi les articles complémentaires de data/eval/citations_complementaires.json (annotés après observation des réponses, règle et justification par article dans le fichier ; biais possible en faveur du système).

## Motifs de refus

| Configuration | dans:modele | hors:modele |
|---|---|---|
| dense | 0 | 8 |
| dense+bm25 | 3 | 8 |
| dense+bm25+rerank | 2 | 8 |

## Limites de cette évaluation

- 40 + 8 questions rédigées par l'auteur du système : un écart d'une question vaut 0,025 sur une métrique moyenne ; les différences inférieures sont du bruit.
- Le juge RAGAS est un LLM : ses scores ne sont pas strictement reproductibles d'un appel à l'autre, même à température 0 ; les prompts RAGAS sont en anglais pour un corpus en français.
- Si le juge et le générateur sont le même modèle, un biais d'auto-préférence est possible.
