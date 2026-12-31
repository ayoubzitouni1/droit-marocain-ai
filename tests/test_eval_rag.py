"""Logique de reprise du juge RAGAS (sans réseau ni LLM : judge_batch est remplacé).

    python -m unittest tests/test_eval_rag.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eval_rag  # noqa: E402


def gen_row(i, refused=False):
    return {"id": f"q{i:02d}", "perimetre": True, "refused": refused, "question": f"Q{i}",
            "answer": "Réponse (article 1).", "contexts": ["c"], "reference": "r",
            "generator": "groq:x", "categorie": "c", "type": "t", "attendus": [1]}


class TestJudgeResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "generations").mkdir()
        rows = [gen_row(1), gen_row(2), gen_row(3, refused=True)]
        (root / "generations" / "dense.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        self.root = root
        eval_rag.RESULTS = root
        self.args = SimpleNamespace(judge="gemini", judge_model=None, index=str(ROOT / "index"),
                                    configs="dense", force=False, judge_batch=2)
        self.patches = [mock.patch.object(eval_rag, "make_judge", return_value=(None, None, "gemini:m")),
                        mock.patch.object(eval_rag, "preflight"),
                        mock.patch.object(eval_rag, "BGEm3RagasEmbeddings", return_value=None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def scores(self):
        return {d["id"]: d for d in eval_rag.read_jsonl(self.root / "ragas" / "dense.jsonl")}

    def fake(self, fail_ids=()):
        def jb(rows, llm, emb, rc):
            return {r["id"]: {k: (None if r["id"] in fail_ids else 0.9)
                              for k in eval_rag.expected_metrics(r)} for r in rows}
        return jb

    def test_partial_then_resume_only_missing(self):
        with mock.patch.object(eval_rag, "judge_batch", side_effect=self.fake({"q02"})):
            eval_rag.cmd_judge(self.args)
        s = self.scores()
        self.assertEqual(s["q01"]["faithfulness"], 0.9)
        self.assertIsNone(s["q02"]["context_recall"])
        self.assertNotIn("faithfulness", s["q03"])            # refus : pas de faithfulness
        calls = []

        def jb(rows, *a):
            calls.append([r["id"] for r in rows])
            return self.fake()(rows, *a)
        with mock.patch.object(eval_rag, "judge_batch", side_effect=jb):
            eval_rag.cmd_judge(self.args)
        self.assertEqual(calls, [["q02"]])                    # seule la question manquante
        self.assertEqual(self.scores()["q02"]["context_recall"], 0.9)

    def test_complete_config_is_skipped(self):
        with mock.patch.object(eval_rag, "judge_batch", side_effect=self.fake()):
            eval_rag.cmd_judge(self.args)
        with mock.patch.object(eval_rag, "judge_batch") as jb:
            eval_rag.cmd_judge(self.args)
            jb.assert_not_called()

    def test_fully_failed_batch_stops_and_keeps_previous(self):
        with mock.patch.object(eval_rag, "judge_batch", side_effect=self.fake({"q03"})):
            with self.assertRaises(SystemExit):
                eval_rag.cmd_judge(self.args)                 # lot 2 = [q03] entièrement en échec
        self.assertEqual(self.scores()["q01"]["answer_relevancy"], 0.9)   # lot 1 conservé

    def test_gemini_judge_sends_no_seed(self):
        for p in self.patches:
            p.stop()
        self.patches = []
        import os
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GROQ_API_KEY": "k"}):
            llm_g, _, _ = eval_rag.make_judge("gemini", "gemini-3.8-flash")
            llm_q, _, _ = eval_rag.make_judge("groq", "openai/gpt-oss-20b")
        self.assertIsNone(llm_g.langchain_llm.seed)
        self.assertEqual(llm_q.langchain_llm.seed, eval_rag.SEED)


if __name__ == "__main__":
    unittest.main()


class TestCitationPrecisionElargie(unittest.TestCase):
    """Précision élargie : accepte les articles complémentaires annotés, sans toucher la stricte."""

    def row(self, qid, cited, attendus):
        return {"id": qid, "perimetre": True, "refused": False, "cited_articles": cited,
                "attendus": attendus, "context_articles": cited, "generator": "g",
                "refusal_reason": None, "timings": {"retrieval_s": 0.1, "generation_s": 0.1}}

    def test_strict_unchanged_widened_accepts_annotated(self):
        from eval_rag import generation_metrics
        m = generation_metrics([self.row("q02", [16, 17], [16])])     # 17 accepté pour q02
        self.assertEqual(m["citation_precision"][0], 0.5)
        self.assertEqual(m["citation_precision_elargie"][0], 1.0)

    def test_rejected_pair_stays_an_error(self):
        from eval_rag import generation_metrics
        m = generation_metrics([self.row("q22", [231, 232], [231])])  # 232 refusé pour q22
        self.assertEqual(m["citation_precision_elargie"][0], 0.5)

    def test_annotations_are_disjoint_and_justified(self):
        import json
        from pathlib import Path
        d = json.loads((Path(__file__).resolve().parents[1] / "data/eval/citations_complementaires.json")
                       .read_text(encoding="utf-8"))
        qs = json.loads((Path(__file__).resolve().parents[1] / "data/eval/questions.json")
                        .read_text(encoding="utf-8"))
        attendus = {q["id"]: set(q["articles_attendus"]) for q in qs["questions"]}
        for q, arts in d["acceptes"].items():
            for a, why in arts.items():
                self.assertNotIn(int(a), attendus[q])                 # pas de doublon avec l'attendu
                self.assertNotIn(a, d["refuses"].get(q, {}))           # jamais accepté ET refusé
                self.assertGreater(len(why), 20)                       # justification écrite
