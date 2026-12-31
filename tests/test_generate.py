"""Tests déterministes des garde-fous de src/generate.py (sans LLM ni GPU).

    python -m unittest tests/test_generate.py -v
"""
import re
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate import (DISCLAIMER, REFUSAL, Generator, RAGPipeline,  # noqa: E402
                      extract_citations, is_refusal)


@dataclass
class FakeHit:
    numero_article: int
    score: float
    chunk_id: str = ""
    text: str = ""
    stages: dict = field(default_factory=dict)


@dataclass
class FakeConfig:
    use_rerank: bool = True


class FakeRetriever:
    config = FakeConfig()

    def __init__(self, arts, score=0.9):
        self.arts, self.score = arts, score

    def retrieve(self, q, config=None, top_k=5):
        return [FakeHit(n, self.score, f"art-{n}") for n in self.arts[:top_k]]


class StubGenerator(Generator):
    name = "stub"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, messages, **kw):
        self.calls += 1
        self.last_messages = messages
        return self.reply


def pipeline(reply, arts=(53, 52), score=0.9, threshold=None):
    gen = StubGenerator(reply)
    rag = RAGPipeline(FakeRetriever(list(arts), score), gen, min_rerank_score=threshold,
                      articles_path=ROOT / "data/processed/articles.json")
    return rag, gen


class TestCitations(unittest.TestCase):
    def test_parenthetical_forms(self):
        self.assertEqual(extract_citations("x (article 53). y (articles 48 et 49) z (art. 41)"),
                         [53, 48, 49, 41])
        self.assertEqual(extract_citations("(Article premier)"), [1])

    def test_inline_reference_is_not_a_source(self):
        self.assertEqual(extract_citations("conformément à l'article 532 ci-dessous (article 41)"), [41])

    def test_loose_forms_count_only_if_in_context(self):
        # formes observées chez Qwen2.5-1.5B (diagnostic)
        self.assertEqual(extract_citations("Selon l'article 143, quinze ans.", [143, 145]), [143])
        self.assertEqual(extract_citations("(205) Au moins vingt-quatre heures.", [205, 206]), [205])
        # renvoi libre vers un article hors contexte : ignoré
        self.assertEqual(extract_citations("conformément à l'article 532", [41]), [])
        # numéro de liste « (1) » : ignoré si l'article 1 n'est pas dans le contexte
        self.assertEqual(extract_citations("(1) Article 502 : deux jours.", [502, 13]), [502])
        # sans contexte : forme explicite seulement (comportement strict)
        self.assertEqual(extract_citations("Selon l'article 143, quinze ans."), [])

    def test_refusal_detection(self):
        self.assertTrue(is_refusal(REFUSAL))
        self.assertTrue(is_refusal("Je ne trouve la réponse à cette question dans les articles."))
        self.assertFalse(is_refusal("Le préavis est de huit jours (article 43)."))
        # refus implicite (Qwen2.5-1.5B, hors périmètre) vs réponse négative sur le fond
        self.assertTrue(is_refusal("Selon le CONTEXTE, il n'y a pas mentionné de taux normal "
                                   "de la TVA au Maroc. (article 494)"))
        self.assertTrue(is_refusal("Le contexte ne contient aucune information sur la TVA (article 494)."))
        self.assertFalse(is_refusal("Il n'y a pas de préavis pendant la période d'essai (article 13)."))


class TestGuards(unittest.TestCase):
    def test_valid_answer_passes_and_gets_disclaimer(self):
        rag, _ = pipeline("96 heures de salaire par année (article 53).")
        r = rag.answer("q")
        self.assertFalse(r.refused)
        self.assertEqual(r.cited_articles, [53])
        self.assertIn(DISCLAIMER, r.answer)

    def test_disclaimer_not_duplicated(self):
        rag, _ = pipeline(f"Réponse (article 53).\n\n{DISCLAIMER}")
        self.assertEqual(rag.answer("q").answer.count("conseil juridique"), 1)

    def test_g1_model_refusal(self):
        rag, _ = pipeline(REFUSAL)
        r = rag.answer("q")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "modele")

    def test_g2_unsourced_answer_is_refused(self):
        rag, _ = pipeline("Le taux de TVA est de 20 %.")
        r = rag.answer("q")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "non_sourcee")
        self.assertEqual(r.raw_answer, "Le taux de TVA est de 20 %.")   # conservé pour analyse

    def test_loose_citation_in_context_is_accepted(self):
        rag, _ = pipeline("Selon l'article 53, 96 heures de salaire par année.")
        r = rag.answer("q")
        self.assertFalse(r.refused)
        self.assertEqual(r.cited_articles, [53])

    def test_loose_mention_out_of_context_alone_is_unsourced(self):
        rag, _ = pipeline("Voir l'article 999 pour le détail.")
        self.assertEqual(rag.answer("q").refusal_reason, "non_sourcee")

    def test_g5_citation_only_answer_is_refused(self):
        # cas réels observés avec Qwen2.5-1.5B
        for raw in ["(articles 52 et 53)",
                    "(1) Article 53 (Livre premier > Titre premier > Chapitre V)\n\n"
                    "(2) Article 52 (Livre premier > Titre premier > Chapitre V)"]:
            rag, _ = pipeline(raw)
            r = rag.answer("q")
            self.assertTrue(r.refused, raw)
            self.assertEqual(r.refusal_reason, "reponse_vide")

    def test_g5_short_real_answer_passes(self):
        rag, _ = pipeline("Le salarié a droit à 96 heures de salaire par année (article 53).")
        self.assertFalse(rag.answer("q").refused)

    def test_user_message_ends_with_citation_reminder(self):
        rag, gen = pipeline("Le montant est de 96 heures (article 53).")
        rag.answer("Combien ?")
        self.assertTrue(gen.last_messages[1]["content"].rstrip().endswith("(article N)."))

    def test_g3_out_of_context_citation_is_refused(self):
        rag, _ = pipeline("Voir (article 53) et (article 999).")
        r = rag.answer("q")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "citation_hors_contexte")

    def test_g4_low_score_refuses_without_calling_llm(self):
        rag, gen = pipeline("ne doit pas être appelé (article 53)", score=0.001, threshold=0.01)
        # question du droit du travail que le texte ne traite pas : motif « score_retrieval »
        r = rag.answer("Quel est le salaire d'un premier emploi de jeune diplômé ?")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "score_retrieval")
        self.assertEqual(gen.calls, 0)

    def test_context_contains_full_articles_and_prompt_rules(self):
        rag, gen = pipeline("Le montant est de 96 heures (article 53).")
        rag.answer("Combien ?")
        system, user = gen.last_messages[0]["content"], gen.last_messages[1]["content"]
        self.assertIn("UNIQUEMENT", system)
        self.assertIn(REFUSAL, system)
        # pas de vrai numéro d'article dans le prompt : le modèle 1.5B recopiait l'exemple
        self.assertIsNone(re.search(r"article\s+\d", system, re.I))
        self.assertIn("[Article 53]", user)
        self.assertIn("240 heures de salaire", user)     # texte intégral de l'art. 53
        self.assertIn("QUESTION : Combien ?", user)

    def test_abrogated_article_context(self):
        rag, gen = pipeline("Cet article est abrogé (article 256).", arts=(256,))
        rag.answer("q")
        self.assertIn("[Article abrogé]", gen.last_messages[1]["content"])


if __name__ == "__main__":
    unittest.main()


class TestApiBodies(unittest.TestCase):
    """Corps de requête des API (sans réseau)."""

    def setUp(self):
        import os
        os.environ.setdefault("GROQ_API_KEY", "test-sans-reseau")

    def test_reasoning_model_gets_room_and_low_effort(self):
        from generate import GroqGenerator
        b = GroqGenerator(model="openai/gpt-oss-120b").request_body([], max_tokens=700)
        self.assertEqual(b["reasoning_effort"], "low")
        self.assertGreaterEqual(b["max_tokens"], 3000)
        self.assertEqual(b["temperature"], 0.0)

    def test_qwen3_hides_reasoning(self):
        from generate import GroqGenerator
        b = GroqGenerator(model="qwen/qwen3.8-27b").request_body([])
        self.assertEqual(b["reasoning_format"], "hidden")

    def test_plain_model_unchanged(self):
        from generate import GroqGenerator
        b = GroqGenerator(model="un-modele-simple").request_body([], max_tokens=700)
        self.assertEqual(b["max_tokens"], 700)
        self.assertNotIn("reasoning_effort", b)

    def test_default_model_and_strip_reasoning(self):
        import os
        from generate import GroqGenerator, strip_reasoning
        os.environ.pop("GROQ_MODEL", None)
        self.assertEqual(GroqGenerator().model, "openai/gpt-oss-120b")
        self.assertEqual(strip_reasoning("<think>calcul</think>\nRéponse (article 53)."),
                         "Réponse (article 53).")


class TestSpeedOptions(unittest.TestCase):
    """Cache des réponses finales et budget de sortie (optimisation de vitesse)."""

    def _rag(self, reply, **kw):
        gen = StubGenerator(reply)
        gen.generate_kwargs = []
        orig = gen.generate

        def generate(messages, **k):
            gen.generate_kwargs.append(k)
            return orig(messages, **k)
        gen.generate = generate
        rag = RAGPipeline(FakeRetriever([53, 52]), gen, articles_path=ROOT / "data/processed/articles.json", **kw)
        return rag, gen

    def test_cache_off_by_default(self):
        rag, gen = self._rag("96 heures (article 53).")
        rag.answer("q"); rag.answer("q")
        self.assertEqual(gen.calls, 2)

    def test_repeated_question_served_from_cache(self):
        rag, gen = self._rag("96 heures (article 53).", answer_cache_size=8)
        a = rag.answer("Combien  d'heures ?")
        b = rag.answer("combien d'heures ?")          # casse et espaces normalisés
        self.assertEqual(gen.calls, 1)
        self.assertEqual(a.answer, b.answer)
        self.assertTrue(b.timings.get("cache"))

    def test_cache_keeps_guard_decision(self):
        rag, gen = self._rag("Réponse sans source.", answer_cache_size=8)
        self.assertTrue(rag.answer("q").refused)
        self.assertTrue(rag.answer("q").refused)        # le refus est servi tel quel, pas la réponse brute
        self.assertEqual(gen.calls, 1)

    def test_cache_is_bounded(self):
        rag, gen = self._rag("96 heures (article 53).", answer_cache_size=2)
        for q in ("a", "b", "c", "a"):
            rag.answer(q)
        self.assertEqual(gen.calls, 4)                  # « a » a été évincé

    def test_max_tokens_passed_to_generator(self):
        rag, gen = self._rag("96 heures (article 53).", max_tokens=321)
        rag.answer("q")
        self.assertEqual(gen.generate_kwargs[-1]["max_tokens"], 321)
