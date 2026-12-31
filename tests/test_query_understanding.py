"""Compréhension de la requête : arabe, fautes, questions multiples, garde-fous en arabe."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from query_understanding import (QUESTION_WORDS, SpellCorrector, damerau, is_arabic,  # noqa: E402
                                 split_questions)

CORPUS = ["Le salarié a droit à un congé annuel payé. Le contrat de travail est conclu par écrit.",
          "L'employeur doit verser l'indemnité de licenciement au salarié licencié.",
          "La période d'essai et le préavis sont fixés par le présent article."]


class TestArabic(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(is_arabic("ما هي مدة فترة الاختبار؟"))
        self.assertTrue(is_arabic("حسب المادة 39، ما هو الخطأ الجسيم؟"))
        self.assertFalse(is_arabic("article 53"))
        self.assertFalse(is_arabic("Quelle est la durée du préavis ?"))
        self.assertFalse(is_arabic("123 ?"))


class TestSplit(unittest.TestCase):
    def test_two_questions(self):
        self.assertEqual(split_questions("Combien de jours de congé payé ? Et quelle est la durée du préavis ?"),
                         ["Combien de jours de congé payé ?", "Quelle est la durée du préavis ?"])

    def test_single_and_short_tail(self):
        q = "Quelle est la durée du préavis ?"
        self.assertEqual(split_questions(q), [q])
        # une relance trop courte reste attachée à la demande précédente
        self.assertEqual(split_questions("Quelle est la durée du préavis ? Et pour un cadre ?"),
                         ["Quelle est la durée du préavis ? Et pour un cadre ?"])

    def test_arabic_question_mark(self):
        self.assertEqual(len(split_questions("ما هي مدة فترة الاختبار للإطار؟ وما هي مدة إجازة الولادة؟")), 2)


class TestSpell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = SpellCorrector(CORPUS, extra_words=QUESTION_WORDS)

    def test_damerau(self):
        self.assertEqual(damerau("contart", "contrat", 2), 1)   # transposition
        self.assertEqual(damerau("preavs", "preavis", 2), 1)
        self.assertGreater(damerau("conge", "contrat", 1), 1)

    def test_fixes_typos(self):
        text, fixes = self.sc.correct("Le contart de travial et l'indemnite de licenciemnet")
        self.assertIn(("contart", "contrat"), fixes)
        self.assertIn(("licenciemnet", "licenciement"), fixes)
        self.assertIn("contrat", text)

    def test_leaves_correct_words(self):
        for q in ("Combien de jours de congé ?", "Le salarié peut-il entrer la nuit ?",
                  "Quelles situations ?", "Les salariés licenciés"):
            self.assertEqual(self.sc.correct(q)[1], [], q)

    def test_accents_restored(self):
        CORP = CORPUS + ["La durée du préavis est fixée. Le salarié est licencié. Il augmente."]
        sc = SpellCorrector(CORP, extra_words=QUESTION_WORDS)
        text, fixes = sc.correct("La duree du preavis")
        self.assertEqual(text, "La durée du préavis")
        self.assertEqual(fixes, [])                       # un accent manquant n'est pas une faute
        # é final ambigu (verbe conjugué ou participe) : pas touché
        self.assertEqual(sc.correct("le conge augmente")[0], "le conge augmente")
        self.assertEqual(sc.correct("Duree")[0], "Durée")  # majuscule conservée

    def test_no_numbers_no_arabic_no_short(self):
        self.assertEqual(self.sc.correct("article 53 du code, 44 heures")[1], [])
        self.assertEqual(self.sc.correct("ما هي مدة")[1], [])
        self.assertEqual(self.sc.correct("ou bein")[1], [])   # mots < 5 lettres : jamais touchés


class TestArabicGuardrails(unittest.TestCase):
    def test_arabic_citations_and_content(self):
        from generate import content_words, extract_citations
        self.assertEqual(extract_citations("يستحق الأجير تعويضا (المادة 53)."), [53])
        self.assertEqual(extract_citations("(المواد 48 و49)"), [48, 49])
        self.assertEqual(extract_citations("Voir (article 53)."), [53])
        # sans les lettres arabes, une réponse en arabe valait 0 mot et était refusée (G4)
        self.assertGreaterEqual(content_words("يستحق الأجير تعويضا عن الفصل (المادة 53)."), 2)
        self.assertEqual(content_words("(المادة 53)"), 0)

    def test_arabic_implicit_refusal(self):
        from generate import is_refusal
        self.assertTrue(is_refusal("لا يتضمن السياق أي معلومة عن الضريبة (المادة 494)."))
        self.assertTrue(is_refusal("لا توجد معلومات حول هذا الموضوع."))
        self.assertFalse(is_refusal("يستحق الأجير عطلة سنوية مدتها يوم ونصف عن كل شهر (المادة 231)."))

    def test_arabic_instruction_only_for_arabic(self):
        from generate import RAGPipeline
        msgs_fr = RAGPipeline.build_messages(None, "Quelle est la durée du préavis ?", ["ctx"])
        msgs_ar = RAGPipeline.build_messages(None, "ما هي مدة الإخطار؟", ["ctx"])
        self.assertNotIn("en arabe", msgs_fr[1]["content"])
        self.assertIn("réponds en arabe", msgs_ar[1]["content"])
        self.assertEqual(msgs_fr[0], msgs_ar[0])          # prompt système inchangé


INDEX = ROOT / "index"


@unittest.skipUnless((INDEX / "bm25.pkl").exists(), "index non construit")
class TestRetrieverIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from retrieve import HybridRetriever, RetrieverConfig
        cls.r = HybridRetriever(INDEX)
        cls.cfg = RetrieverConfig(use_rerank=False, use_dense=False)    # BM25 seul : rapide, sans GPU

    def test_understand(self):
        parts, cfg, info = self.r._understand("Quelle est la duree du preavs ? Et combien de jours de conge payé ?",
                                              self.r.config)
        self.assertEqual(len(parts), 2)
        self.assertIn("parties", info)
        parts, cfg, info = self.r._understand("ما هي مدة الإخطار؟", self.r.config)
        self.assertEqual(info.get("langue"), "ar")
        self.assertFalse(cfg.use_bm25)

    def test_typo_bm25(self):
        clean = self.r.retrieve_articles("indemnité de licenciement", config=self.cfg)[:3]
        typo = self.r.retrieve_articles("idemnite de lcenciement", config=self.cfg)[:3]
        self.assertEqual(clean, typo)
        self.assertTrue(self.r.last_query_info.get("corrections"))

    def test_multi_covers_both(self):
        # BM25 seul classe 1er l'article nommé dans chaque demande : l'entrelacement doit
        # placer les deux en tête, quel que soit le poids lexical de l'autre demande
        q = "Que prévoit l'article 53 sur l'indemnité ? Et que dit l'article 231 sur le congé payé ?"
        arts = self.r.retrieve_articles(q, config=self.cfg)
        self.assertEqual(sorted(arts[:2]), [53, 231])
        self.assertEqual(len(self.r.last_query_info["parties"]), 2)


if __name__ == "__main__":
    unittest.main()
