"""Tests des outils de fine-tuning et de la mesure G4 (sans GPU ni modèle).

    python -m unittest tests/test_training.py -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from benchmark import G4_THRESHOLDS, g4_summary, query_sets  # noqa: E402
from make_synthetic_questions import _ART, eval_questions  # noqa: E402


class TestG4Summary(unittest.TestCase):
    def test_blocked_and_leaked_shares(self):
        rows = ([{"set": "familier", "top_score": s} for s in (0.002, 0.03, 0.9, 0.5)]
                + [{"set": "familier_hors", "top_score": s} for s in (0.001, 0.02)]
                + [{"set": "arabe", "top_score": 0.001}, {"set": "mots_cles", "top_score": 0.9}])
        g = g4_summary(rows)
        self.assertEqual(g["familier"]["0.01"], 0.25)          # 1 question légitime sur 4 bloquée
        self.assertEqual(g["familier_hors"]["0.01"], 0.5)      # 1 hors périmètre sur 2 laissée passer
        self.assertNotIn("arabe", g)                           # G4 ne s'applique pas à l'arabe
        self.assertNotIn("mots_cles", g)
        self.assertEqual(set(G4_THRESHOLDS) <= {float(k) for k in g["familier"] if k[0].isdigit()}, True)


class TestInformalSet(unittest.TestCase):
    def test_informal_set_is_loaded_and_valid(self):
        items = query_sets(ROOT / "data/eval/questions.json", ROOT / "data/eval/keyword_queries.json",
                           only_robustness=True)
        fam = [q for s, q in items if s == "familier"]
        hors = [q for s, q in items if s == "familier_hors"]
        self.assertGreaterEqual(len(fam), 25)
        self.assertGreaterEqual(len(hors), 5)
        arts = json.loads((ROOT / "data/processed/articles.json").read_text(encoding="utf-8"))
        arts = arts.get("articles", arts) if isinstance(arts, dict) else arts
        known = {a["numero_article"] for a in arts}
        for q in fam:                                          # chaque article attendu existe
            self.assertTrue(q["articles_attendus"] and set(q["articles_attendus"]) <= known, q["id"])


class TestSyntheticFilters(unittest.TestCase):
    def test_article_numbers_are_rejected(self):
        for q in ("Que prévoit l'article 53 ?", "selon art. 13, quelle règle", "Articles 152 et 154 ?"):
            self.assertTrue(_ART.search(q), q)
        self.assertFalse(_ART.search("Combien de jours de congé annuel ?"))

    def test_leak_filter_covers_every_evaluation_set(self):
        ev = eval_questions()
        self.assertIn("c'est quoi le premier salaire un jeune diplômé ?", ev)      # familier
        self.assertIn("Quelle est la peine de prison prévue par le Code pénal pour un vol simple ?", ev)
        fautes = json.loads((ROOT / "data/eval/robustesse/questions_fautes.json").read_text(encoding="utf-8"))
        self.assertIn(fautes["questions"][0]["question"], ev)
        self.assertGreater(len(ev), 200)


if __name__ == "__main__":
    unittest.main()
