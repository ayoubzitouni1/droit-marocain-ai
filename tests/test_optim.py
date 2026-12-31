"""Tests des optimisations de l'étape 3 (sans LLM ; sans GPU ni modèle à télécharger).

    python -m unittest tests/test_optim.py -v

Les tests qui lisent l'index (BM25, chunks) sont ignorés s'il n'a pas encore été construit.
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from generate import DISCLAIMER, REFUSAL, Generator  # noqa: E402
from retrieve import RetrieverConfig, referenced_articles, rerank_dtype_for  # noqa: E402
from tests.test_generate import FakeRetriever, pipeline  # noqa: E402

INDEX = ROOT / "index"


class TestArticleReference(unittest.TestCase):
    def test_pure_references(self):
        for q, exp in [("article 53", [53]), ("Article 53 ?", [53]), ("art. 53", [53]),
                       ("l'article 53", [53]), ("L’article 53", [53]), ("articles 53 et 54", [53, 54]),
                       ("article 53 du code du travail", [53]), ("article53", [53])]:
            self.assertEqual(referenced_articles(q), exp, q)

    def test_questions_are_not_shortcut(self):
        # une question qui cite un article au passage peut avoir sa réponse ailleurs
        for q in ["L'article 39 prévoit-il une faute grave ?", "36 mois",
                  "Quelle est la durée du préavis (article 43) ?", "article"]:
            self.assertEqual(referenced_articles(q), [], q)


class TestRerankDtype(unittest.TestCase):
    def props(self, name, major):
        from types import SimpleNamespace
        return SimpleNamespace(name=name, major=major, minor=5)

    def test_rule(self):
        import torch
        cases = [("Tesla T4", 7, "fp16"), ("NVIDIA GeForce GTX 1650 Ti", 7, "fp32"),
                 ("Tesla P100-PCIE-16GB", 6, "fp32"), ("NVIDIA A100-SXM4-40GB", 8, "fp16")]
        for name, major, exp in cases:
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "get_device_properties", return_value=self.props(name, major)), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("RAG_RERANK_DTYPE", None)
                self.assertEqual(rerank_dtype_for("auto"), exp, name)

    def test_cpu_and_override(self):
        import torch
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            os.environ.pop("RAG_RERANK_DTYPE", None)
            self.assertEqual(rerank_dtype_for("auto"), "fp32")
        with mock.patch.dict(os.environ, {"RAG_RERANK_DTYPE": "fp16"}):
            self.assertEqual(rerank_dtype_for("auto"), "fp16")
        self.assertEqual(rerank_dtype_for("fp32"), "fp32")


class ChunkGenerator(Generator):
    name = "stub-stream"

    def __init__(self, pieces):
        self.pieces = pieces

    def generate(self, messages, **kw):
        return "".join(self.pieces)

    def stream(self, messages, **kw):
        yield from self.pieces


class TestStreaming(unittest.TestCase):
    def run_stream(self, pieces, arts=(53, 52)):
        rag, _ = pipeline("", arts)
        rag.generator = ChunkGenerator(pieces)
        return list(rag.answer_stream("q", None)), rag

    def test_events_and_same_result_as_answer(self):
        pieces = ["Le salarié ", "a droit à un préavis ", "(article 53)."]
        evs, rag = self.run_stream(pieces)
        self.assertEqual([e["type"] for e in evs], ["retrieval", "delta", "delta", "delta", "final"])
        self.assertEqual(evs[-2]["text"], "".join(pieces))            # deltas cumulés
        final = evs[-1]["answer"]
        self.assertFalse(final.refused)
        self.assertEqual(final.cited_articles, [53])
        self.assertIn("ttft_s", final.timings)
        ref = rag.answer("q")                                           # chemin non diffusé
        self.assertEqual((ref.answer, ref.refused, ref.cited_articles),
                         (final.answer, final.refused, final.cited_articles))

    def test_guards_apply_to_streamed_text(self):
        # le brouillon diffusé n'est pas sourcé : la réponse finale doit être un refus (G2)
        evs, _ = self.run_stream(["Le préavis ", "est de huit jours."])
        final = evs[-1]["answer"]
        self.assertTrue(final.refused)
        self.assertEqual(final.refusal_reason, "non_sourcee")
        self.assertTrue(final.answer.startswith(REFUSAL))
        self.assertTrue(final.answer.endswith(DISCLAIMER))

    def test_out_of_context_citation_refused_when_streamed(self):
        evs, _ = self.run_stream(["Voir ", "(article 999)."])
        self.assertEqual(evs[-1]["answer"].refusal_reason, "citation_hors_contexte")


class TestSSE(unittest.TestCase):
    def test_utf8_bytes_and_citation(self):
        # régression : décodées en Latin-1, l'accent et l'espace insécable fine (U+202F)
        # de « (article 184) » étaient corrompus et la citation n'était plus reconnue
        from generate import extract_citations, parse_sse
        import json as _j
        def ev(obj):
            return ("data: " + _j.dumps(obj, ensure_ascii=False)).encode("utf-8")
        lines = [b"", ev({"choices": [{"delta": {"content": "Le salarié a droit "}}]}), b": keep-alive",
                 ev({"choices": [{"delta": {"content": "au préavis (article 184)."}}]}),
                 ev({"choices": [], "x_groq": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}}),
                 b"data: [DONE]", ev({"choices": [{"delta": {"content": "ignoré"}}]})]
        out = list(parse_sse(lines))
        text = "".join(v for k, v in out if k == "text")
        self.assertEqual(text, "Le salarié a droit au préavis (article 184).")
        self.assertEqual(extract_citations(text, [184]), [184])
        self.assertEqual([v for k, v in out if k == "usage"][0]["completion_tokens"], 5)


@unittest.skipUnless((INDEX / "bm25.pkl").exists(), "index non construit")
class TestRetrieverFastPaths(unittest.TestCase):
    """Sans encodeur ni reranker (dense et rerank désactivés) : aucun modèle n'est chargé."""

    @classmethod
    def setUpClass(cls):
        from retrieve import HybridRetriever
        cls.R = HybridRetriever
        cls.cfg = RetrieverConfig(use_dense=False, use_rerank=False)

    def test_article_lookup_first(self):
        r = self.R(INDEX)
        hits = r.retrieve("article 53", config=self.cfg, top_k=5)
        self.assertEqual(hits[0].numero_article, 53)
        self.assertTrue(hits[0].stages.get("article_lookup"))
        self.assertEqual(r.last_timings.get("article_lookup"), 1.0)
        two = r.retrieve("articles 53 et 54", config=self.cfg, top_k=5)
        self.assertEqual([h.numero_article for h in two[:2]], [53, 54])

    def test_article_lookup_can_be_disabled(self):
        r = self.R(INDEX)
        r.retrieve("article 53", config=self.cfg, top_k=5, article_lookup=False)
        self.assertNotIn("article_lookup", r.last_timings)

    def test_unknown_article_falls_back(self):
        hits = self.R(INDEX).retrieve("article 9999", config=self.cfg, top_k=5)
        self.assertTrue(all(h.numero_article != 9999 for h in hits))

    def test_cache(self):
        r = self.R(INDEX, cache_size=2)
        a = r.retrieve("durée du congé de maternité", config=self.cfg, top_k=5)
        self.assertNotIn("cache_hit", r.last_timings)
        b = r.retrieve("  Durée du congé  de maternité ", config=self.cfg, top_k=5)   # même requête normalisée
        self.assertEqual(r.last_timings.get("cache_hit"), 1.0)
        self.assertEqual([h.chunk_id for h in a], [h.chunk_id for h in b])
        b[0].stages["x"] = 1                                   # une copie : le cache n'est pas modifié
        c = r.retrieve("durée du congé de maternité", config=self.cfg, top_k=5)
        self.assertNotIn("x", c[0].stages)
        r.retrieve("q1", config=self.cfg); r.retrieve("q2", config=self.cfg)          # éviction LRU
        self.assertEqual(len(r._cache), 2)

    def test_cache_disabled_by_default(self):
        r = self.R(INDEX)
        r.retrieve("préavis", config=self.cfg); r.retrieve("préavis", config=self.cfg)
        self.assertNotIn("cache_hit", r.last_timings)


if __name__ == "__main__":
    unittest.main()


class TestCitationAlinea(unittest.TestCase):
    """« (article 496, 2°) » ou « (article 533, 3) » : alinéa, pas un deuxième article.
    Bug observé sur Qwen 7B : G3 refusait à tort des réponses sourcées (16 cas sur 934)."""

    def test_alinea_degre(self):
        from generate import extract_citations
        self.assertEqual(extract_citations("(article 496, 2°)"), [496])

    def test_alinea_petit_nombre(self):
        from generate import extract_citations
        self.assertEqual(extract_citations("(article 533, 3)"), [533])

    def test_listes_inchangees(self):
        from generate import extract_citations
        self.assertEqual(extract_citations("(articles 152, 154 et 156)"), [152, 154, 156])
        self.assertEqual(extract_citations("(articles 6 et 7)"), [6, 7])
        self.assertEqual(extract_citations("(articles 48 à 49)"), [48, 49])

    def test_g3_ne_refuse_plus(self):
        from generate import explicit_out_of_context
        self.assertFalse(explicit_out_of_context("Trois mois (article 496, 2°).", [496, 498]))
        self.assertTrue(explicit_out_of_context("Trois mois (article 12).", [496, 498]))
