# Évaluation du retrieval (niveau article)

40 questions dans le périmètre ; GPU : NVIDIA GeForce GTX 1650 Ti ; 2026-12-09T18:37:20+00:00

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | s/requête |
|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.888 | 0.06 |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.0 |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.06 |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 17.78 |

## Questions de type « lexical » (n=12)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| dense | 0.750 | 1.000 | 1.000 | 0.875 |
| bm25 | 0.667 | 0.917 | 1.000 | 0.780 |
| dense+bm25 | 0.833 | 1.000 | 1.000 | 0.903 |
| dense+bm25+rerank | 0.833 | 1.000 | 1.000 | 0.917 |

## Questions de type « multi » (n=2)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| dense | 0.500 | 0.750 | 0.750 | 1.000 |
| bm25 | 0.250 | 0.750 | 0.750 | 0.750 |
| dense+bm25 | 0.500 | 0.750 | 0.750 | 1.000 |
| dense+bm25+rerank | 0.500 | 0.750 | 0.750 | 1.000 |

## Questions de type « semantique » (n=26)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| dense | 0.808 | 1.000 | 1.000 | 0.886 |
| bm25 | 0.500 | 0.808 | 0.846 | 0.617 |
| dense+bm25 | 0.577 | 0.885 | 0.923 | 0.716 |
| dense+bm25+rerank | 0.846 | 0.923 | 0.962 | 0.884 |

## Échecs à k=5 (au moins un article attendu absent du top 5)

| Question | Attendus | dense | bm25 | dense+bm25 | dense+bm25+rerank |
|---|---|---|---|---|---|
| q27 | [143] | ✓ | ✗ [156, 162, 450, 586, 274] | ✓ | ✓ |
| q31 | [414, 415] | ✗ [414, 398, 408, 410, 402] | ✗ [414, 421, 403, 420, 417] | ✗ [414, 398, 410, 420, 396] | ✗ [414, 398, 408, 396, 426] |
| q34 | [430] | ✓ | ✗ [437, 451, 450, 462, 447] | ✗ [437, 451, 447, 434, 450] | ✗ [438, 447, 437, 451, 66] |
| q35 | [533] | ✓ | ✗ [176, 174, 177, 175, 172] | ✗ [172, 175, 176, 178, 173] | ✓ |
| q38 | [496] | ✓ | ✗ [319, 102, 497, 499, 271] | ✓ | ✓ |
| q39 | [500] | ✓ | ✗ [498, 347, 456, 212, 1] | ✗ [498, 496, 347, 495, 497] | ✗ [498, 496, 190, 502, 508] |
| q40 | [502] | ✓ | ✗ [14, 13, 49, 154, 165] | ✓ | ✓ |

## Score du 1er résultat après reranking (pour calibrer le refus)

- Dans le périmètre (n=40) : min 0.032, médiane 0.941, max 1.000
- Hors périmètre (n=8) : min 0.000, médiane 0.003, max 0.011

| Hors périmètre | Score | Top 5 |
|---|---|---|
| h01 (droit pénal) | 0.003 | [12, 300, 151, 531, 278] |
| h02 (droit pénal) | 0.002 | [395, 416, 299, 12, 429] |
| h03 (droit pénal) | 0.007 | [39, 12, 150, 37, 300] |
| h04 (fiscalité) | 0.000 | [375, 348, 515, 494, 201] |
| h05 (fiscalité) | 0.011 | [387, 350, 4, 201, 389] |
| h06 (fiscalité) | 0.000 | [1, 387, 4, 76, 416] |
| h07 (droit de la famille) | 0.003 | [274, 145, 147, 191, 143] |
| h08 (droit de la famille) | 0.001 | [98, 581, 563, 97, 41] |
