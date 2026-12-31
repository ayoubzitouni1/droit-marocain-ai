"""Tests de G6 (vérification des affirmations), du périmètre des questions (G0, motifs de
refus), du lexique familier, et de la bascule Groq / modèle local.

    python -m unittest tests/test_verification.py -v

Les tests unitaires n'utilisent ni modèle ni réseau. Les tests d'intégration (classe
TestG6RealNLI) chargent le modèle NLI local (mDeBERTa, CPU) et sont ignorés s'il n'est pas
dans le cache Hugging Face.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import generate  # noqa: E402
from generate import (REFUSAL, FallbackGenerator, Generator, extract_citations,  # noqa: E402
                      groq_key_status, read_env_value)
from query_understanding import legal_expansion, question_scope  # noqa: E402
from test_generate import FakeRetriever, StubGenerator, pipeline  # noqa: E402
from verify_claims import (ClaimCheck, Verification, extract_values, split_units,  # noqa: E402
                           value_supported)

ARTICLES = {a["numero_article"]: a["texte"] for a in
            json.loads((ROOT / "data/processed/articles.json").read_text(encoding="utf-8"))["articles"]}


# ----------------------------------------------------------------------------------------
# C. Valeurs chiffrées
# ----------------------------------------------------------------------------------------
class TestNumbers(unittest.TestCase):
    def test_digits_words_and_units(self):
        self.assertEqual(extract_values("2288 heures par année ou 44 heures par semaine"),
                         [(2288.0, "heure"), (44.0, "heure")])
        self.assertEqual(extract_values("deux mille deux cent quatre-vingt-huit heures"), [(2288.0, "heure")])
        self.assertEqual(extract_values("quatorze semaines"), [(14.0, "semaine")])
        self.assertEqual(extract_values("trente-six mois"), [(36.0, "mois")])
        self.assertEqual(extract_values("quatre-vingt-dix jours"), [(90.0, "jour")])

    def test_half_and_percent(self):
        self.assertEqual(extract_values("un jour et demi par mois de service"), [(1.5, "jour")])
        self.assertEqual(extract_values("majoration de 25 % ou de 50%"), [(25.0, "pct"), (50.0, "pct")])
        self.assertEqual(extract_values("vingt-cinq pour cent"), [(25.0, "pct")])

    def test_article_numbers_and_articles_are_not_values(self):
        self.assertEqual(extract_values("selon l'article 53 (articles 48 et 49)"), [])
        self.assertEqual(extract_values("un salarié a droit à un congé"), [])        # « un » article
        self.assertEqual(extract_values("au 4e alinéa de la loi n° 65-99"), [])

    def test_equivalences_are_exact_only(self):
        self.assertTrue(value_supported(98, "jour", [(14.0, "semaine")]))          # 14 × 7
        self.assertTrue(value_supported(18, "mois", [(1.5, "an")]))                 # 1,5 × 12
        self.assertFalse(value_supported(16, "semaine", [(14.0, "semaine")]))
        self.assertFalse(value_supported(14, "jour", [(14.0, "semaine")]))          # mauvaise unité
        self.assertFalse(value_supported(3, "jour", [(1.5, "jour")]))


# ----------------------------------------------------------------------------------------
# A. Découpage en affirmations
# ----------------------------------------------------------------------------------------
class TestSplit(unittest.TestCase):
    def test_disclaimer_on_same_line_is_dropped_not_the_claims(self):
        units, _ = split_units("La durée légale est de 44 heures par semaine dans les activités "
                               "non agricoles. Cette réponse est fournie à titre informatif et ne "
                               "constitue pas un conseil juridique.")
        self.assertEqual([u.is_claim for u in units], [True])

    def test_repetition_loop_is_collapsed(self):
        s = "Le congé annuel payé peut être utilisé pour compenser la perte de temps. "
        units, repeats = split_units(s * 4)
        self.assertEqual(len(units), 1)
        self.assertEqual(repeats, 3)

    def test_bullets_inherit_their_lead_and_citations_stick(self):
        units, _ = split_units("La salariée a droit :\n- à quatorze semaines de congé (article 152)\n"
                               "Le congé peut être prolongé. (article 154)")
        self.assertFalse(units[0].is_claim)
        self.assertIn("La salariée a droit", units[1].hypothesis)
        self.assertNotIn("article", units[1].hypothesis)                          # citation retirée
        self.assertTrue(units[2].text.endswith("(article 154)"))                   # rattachée


# ----------------------------------------------------------------------------------------
# D. Décision dans le pipeline (vérificateur simulé : pas de modèle)
# ----------------------------------------------------------------------------------------
class FakeVerifier:
    def __init__(self, decision, answer="", reason=None, article=53):
        self.decision, self.answer, self.reason, self.article = decision, answer, reason, article
        self.calls = 0

    def verify(self, raw, arts, extract, question=None):
        self.calls += 1
        self.arts = arts
        status = {"rejet": "contredite", "partielle": "non_justifiee", "ok": "verifiee"}[self.decision]
        claims = [ClaimCheck(raw, status, self.article, [], 0.9, 0.0)]
        return Verification(self.decision, self.reason, self.answer, claims, 0, [self.article], 0.01, 2)


class TestPipelineG6(unittest.TestCase):
    def test_rejection_becomes_refusal_with_reason(self):
        rag, _ = pipeline("Le congé sert à compenser les absences (article 53).")
        rag.verifier = FakeVerifier("rejet", reason="affirmation_contredite")
        r = rag.answer("Combien de jours de congé ?")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "affirmation_contredite")
        self.assertIn(REFUSAL, r.answer)
        self.assertEqual(r.verification["decision"], "rejet")
        self.assertIn("verify_s", r.timings)

    def test_partial_answer_keeps_verified_text_and_says_so(self):
        rag, _ = pipeline("A (article 53). B inventé.")
        rag.verifier = FakeVerifier("partielle", answer="A (article 53).")
        r = rag.answer("Combien ?")
        self.assertFalse(r.refused)
        self.assertTrue(r.answer.startswith("A (article 53)."))
        self.assertIn("retirée", r.answer)
        self.assertNotIn("inventé", r.answer)

    def test_uncited_but_verified_answer_is_no_longer_refused(self):
        # avant G6 : refus « non_sourcee » (cas « durée légale du travail » de Qwen 1.5B)
        rag, _ = pipeline("Le montant est de 96 heures de salaire.")
        self.assertEqual(rag.answer("Combien ?").refusal_reason, "non_sourcee")
        rag.verifier = FakeVerifier("ok", answer="Le montant est de 96 heures de salaire (article 53).")
        r = rag.answer("Combien ?")
        self.assertFalse(r.refused)
        self.assertEqual(r.cited_articles, [53])

    def test_out_of_context_citation_still_refused_before_g6(self):
        rag, _ = pipeline("Voir (article 999).")
        rag.verifier = FakeVerifier("ok", answer="x (article 53).")
        r = rag.answer("Combien ?")
        self.assertEqual(r.refusal_reason, "citation_hors_contexte")
        self.assertEqual(rag.verifier.calls, 0)

    def test_verifier_receives_the_text_given_to_the_model(self):
        rag, _ = pipeline("Le montant est de 96 heures (article 53).")
        rag.verifier = FakeVerifier("ok", answer="Le montant est de 96 heures (article 53).")
        rag.answer("Combien ?")
        self.assertEqual(set(rag.verifier.arts), {53, 52})
        self.assertIn("96 heures", rag.verifier.arts[53])


# ----------------------------------------------------------------------------------------
# Périmètre des questions (G0 et motifs de refus)
# ----------------------------------------------------------------------------------------
class TestScope(unittest.TestCase):
    def test_question_scope(self):
        self.assertFalse(question_scope("comment on divorce au maroc ?")["labour"])
        self.assertFalse(question_scope("c'est combien la TVA au maroc ?")["labour"])
        self.assertTrue(question_scope("licenciement abusif")["labour"])
        self.assertTrue(question_scope("je suis enceinte combien de temps de congé")["labour"])
        self.assertEqual(question_scope("Que prévoit la jurisprudence sur le licenciement ?")["hors_corpus"],
                         "jurisprudence")
        self.assertIsNone(question_scope("Quelle est la durée du congé annuel ?")["hors_corpus"])

    def test_jurisprudence_refused_without_llm_and_points_to_articles(self):
        rag, gen = pipeline("ne doit pas être appelé (article 53)", score=0.95, threshold=0.01)
        r = rag.answer("Que prévoit la jurisprudence sur le licenciement ?")
        self.assertTrue(r.refused)
        self.assertEqual(r.refusal_reason, "hors_corpus")
        self.assertEqual(gen.calls, 0)
        self.assertIn("jurisprudence", r.answer)

    def test_low_score_reason_depends_on_the_question(self):
        rag, gen = pipeline("ne doit pas être appelé (article 53)", score=0.001, threshold=0.01)
        self.assertEqual(rag.answer("comment on divorce au maroc ?").refusal_reason, "hors_domaine")
        self.assertEqual(rag.answer("congé ?").refusal_reason, "precision_requise")
        self.assertEqual(rag.answer("Quel salaire pour un premier emploi de jeune diplômé ?").refusal_reason,
                         "score_retrieval")
        self.assertEqual(gen.calls, 0)

    def test_short_question_with_good_score_is_answered(self):
        rag, gen = pipeline("Le salarié licencié abusivement a droit à des dommages-intérêts (article 53).",
                            score=0.9, threshold=0.01)
        r = rag.answer("licenciement abusif")
        self.assertFalse(r.refused)
        self.assertEqual(gen.calls, 1)

    def test_article_lookup_is_never_precision_requise(self):
        rag, _ = pipeline("x", score=0.001, threshold=0.01)
        self.assertNotEqual(rag.answer("article 53").refusal_reason, "precision_requise")


class TestLexicon(unittest.TestCase):
    def test_everyday_words_map_to_code_terms(self):
        self.assertIn("grossesse", legal_expansion("je suis enceinte combien de temps de congé"))
        self.assertIn("licenciement", legal_expansion("mon patron m'a viré"))
        self.assertIn("employeur", legal_expansion("mon patron m'a viré"))
        self.assertEqual(legal_expansion("Quelle est la durée légale du travail ?"), "")


# ----------------------------------------------------------------------------------------
# Groq : clé, repli
# ----------------------------------------------------------------------------------------
class Boom(Generator):
    name = "groq:test"

    def generate(self, messages, **kw):
        raise RuntimeError("Groq HTTP 401")

    def stream(self, messages, **kw):
        raise RuntimeError("Groq HTTP 401")
        yield ""                                              # noqa — générateur


class HalfStream(Generator):
    name = "groq:test"

    def generate(self, messages, **kw):
        return "x"

    def stream(self, messages, **kw):
        yield "début "
        raise RuntimeError("coupure réseau")


class TestGroq(unittest.TestCase):
    def test_key_status_never_needs_network_for_obvious_cases(self):
        self.assertEqual(groq_key_status(None)[0], "absente")
        self.assertEqual(groq_key_status("abc123")[0], "format")

    def test_key_status_refused_and_ok(self):
        class R:
            def __init__(self, code): self.status_code = code
        with mock.patch("requests.get", return_value=R(401)):
            state, msg = groq_key_status("gsk_" + "x" * 20)
        self.assertEqual(state, "refusee")
        self.assertNotIn("gsk_", msg)                            # la clé n'apparaît jamais
        with mock.patch("requests.get", return_value=R(200)):
            self.assertEqual(groq_key_status("gsk_" + "x" * 20)[0], "ok")

    def test_read_env_value_reads_current_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("# commentaire\nGROQ_API_KEY=\"gsk_abc\"\nAUTRE=1\n", encoding="utf-8")
            self.assertEqual(read_env_value("GROQ_API_KEY", p), "gsk_abc")
            p.write_text("GROQ_API_KEY=gsk_new\n", encoding="utf-8")
            self.assertEqual(read_env_value("GROQ_API_KEY", p), "gsk_new")
            self.assertIsNone(read_env_value("ABSENTE", p))

    def test_fallback_on_error(self):
        local = StubGenerator("réponse locale (article 53).")
        local.name = "local:qwen"
        g = FallbackGenerator(Boom(), fallback=local)
        self.assertEqual(g.generate([]), "réponse locale (article 53).")
        self.assertEqual(g.name, "local:qwen")
        self.assertIn("401", g.last_fallback)
        self.assertEqual(list(g.stream([])), ["réponse locale (article 53)."])

    def test_fallback_is_lazy(self):
        built = []

        def factory():
            built.append(1)
            s = StubGenerator("ok")
            s.name = "local:qwen"
            return s
        g = FallbackGenerator(HalfStream(), fallback_factory=factory)
        self.assertEqual(g.generate([]), "x")
        self.assertEqual(built, [])                              # pas chargé tant qu'inutile

    def test_no_splicing_after_first_chunk(self):
        local = StubGenerator("autre")
        g = FallbackGenerator(HalfStream(), fallback=local)
        out = []
        with self.assertRaises(RuntimeError):
            for p in g.stream([]):
                out.append(p)
        self.assertEqual(out, ["début "])
        self.assertEqual(local.calls, 0)

    def test_pipeline_reports_the_generator_that_answered(self):
        local = StubGenerator("Le montant est de 96 heures (article 53).")
        local.name = "local:qwen"
        rag, _ = pipeline("x")
        rag.generator = FallbackGenerator(Boom(), fallback=local)
        r = rag.answer("Combien ?")
        self.assertFalse(r.refused)
        self.assertEqual(r.generator, "local:qwen")


class TestAppGroqHotReload(unittest.TestCase):
    """Clé ajoutée dans .env après le lancement : prise en compte à la question suivante."""

    def test_new_key_switches_to_groq_without_restart(self):
        import app as appmod
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text("GROQ_API_KEY=invalide\n", encoding="utf-8")
            local = StubGenerator("ok (article 14).")
            local.name = "local:qwen"
            with mock.patch.object(appmod, "ENV_PATH", env), \
                    mock.patch.object(appmod, "read_env_value", lambda n: read_env_value(n, env)), \
                    mock.patch.object(appmod, "QwenLocalGenerator", lambda model: local), \
                    mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}):
                a = appmod.App("auto", retriever_obj=FakeRetriever([14]), min_score=None)
                self.assertIs(a.rag.generator, local)
                self.assertIn("gsk_", a.groq_status)             # motif, pas la clé
                env.write_text("GROQ_API_KEY=gsk_" + "y" * 20 + "\n", encoding="utf-8")
                os.utime(env, (a._env_mtime + 5, a._env_mtime + 5))
                with mock.patch.object(appmod, "groq_key_status", lambda k: ("ok", "clé Groq valide")):
                    a.refresh_generator()
                self.assertIsInstance(a.rag.generator, FallbackGenerator)
                self.assertIs(a.rag.generator.fallback, local)    # le local reste en repli


# ----------------------------------------------------------------------------------------
# Intégration : vrai modèle NLI (CPU)
# ----------------------------------------------------------------------------------------
def _nli_cached() -> bool:
    from verify_claims import NLI_MODEL
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    return (hub / ("models--" + NLI_MODEL.replace("/", "--"))).exists()


@unittest.skipUnless(_nli_cached(), "modèle NLI absent du cache")
class TestG6RealNLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from verify_claims import ClaimVerifier
        cls.v = ClaimVerifier(device="cpu")

    def check(self, answer, arts):
        return self.v.verify(answer, {n: ARTICLES[n] for n in arts}, extract_citations)

    def test_invented_explanation_with_real_citation_is_rejected(self):
        # sortie réelle de Qwen2.5-1.5B (13/12/2026), boucle de répétition comprise
        s = ("Le congé annuel payé peut être utilisé pour compenser la perte de temps due à des absences "
             "professionnelles, mais il ne peut pas être utilisé pour compenser la perte de temps due à des "
             "absences personnelles. ")
        r = self.check(s * 3 + "La durée du congé annuel payé est établie notamment par le Article 231.",
                       [240, 232, 231, 238, 235])
        self.assertEqual(r.decision, "rejet")
        self.assertGreaterEqual(r.repeats_removed, 2)

    def test_correct_uncited_answer_gets_its_source(self):
        r = self.check("La durée légale du travail est fixée à 2288 heures par année ou 44 heures par semaine "
                       "dans les activités non agricoles. Dans les activités agricoles, elle est fixée à 2496 "
                       "heures dans l'année.", [184, 188, 189, 191, 17])
        self.assertEqual(r.decision, "ok")
        self.assertEqual(r.cited, [184])
        self.assertIn("(article 184)", r.answer)

    def test_wrong_number_is_rejected(self):
        r = self.check("Le salarié a droit à un congé annuel payé de trois jours par mois de service (article 231).",
                       [231, 232])
        self.assertEqual(r.decision, "rejet")
        self.assertEqual(r.reason, "chiffre_non_justifie")

    def test_number_in_words_and_equivalent_unit_accepted(self):
        r = self.check("La salariée enceinte a droit à un congé de maternité de 98 jours (article 152).", [152, 153])
        self.assertNotEqual(r.reason, "chiffre_non_justifie")
        r = self.check("La salariée a droit à un congé de maternité de quatorze semaines (article 152).", [152, 153])
        self.assertEqual(r.decision, "ok")

    def test_contradiction_is_rejected(self):
        r = self.check("La période d'essai ne peut jamais être renouvelée (article 14).", [14, 13])
        self.assertIn(r.decision, ("rejet",))

    def test_right_content_wrong_article_gets_corrected_citation(self):
        # contenu de l'article 184, citation de l'article 17 (fourni, mais hors sujet)
        r = self.check("La durée légale du travail est de 44 heures par semaine dans les activités non "
                       "agricoles (article 17).", [184, 17])
        self.assertEqual(r.decision, "ok")
        self.assertIn("(article 184)", r.answer)
        self.assertNotIn("(article 17)", r.answer)

    def test_unknown_article_mention_is_not_verified(self):
        r = self.check("Le préavis de démission est défini par les articles 43 et 51 du Code du travail.", [70, 59])
        self.assertEqual(r.decision, "rejet")


class TestG6Calibration(unittest.TestCase):
    """Cas relevés au benchmark de bout en bout du 13/12/2026 (sorties réelles de Qwen 1.5B)."""

    @classmethod
    def setUpClass(cls):
        from verify_claims import ClaimVerifier
        cls.v = ClaimVerifier(device="cpu")

    def check(self, answer, arts, question=None):
        return self.v.verify(answer, {n: ARTICLES[n] for n in arts}, extract_citations, question=question)

    def test_attribution_phrases_are_neutralised(self):
        from verify_claims import neutral_hypothesis as n
        self.assertEqual(n("La période d'essai est de trois mois selon l'article 14 du CONTEXTE."),
                         "La période d'essai est de trois mois.")
        self.assertEqual(n("L'article 232 précise que la durée est augmentée."), "La durée est augmentée.")
        self.assertEqual(n("Selon le Code du travail marocain, le repos dure vingt-quatre heures."),
                         "Le repos dure vingt-quatre heures.")
        self.assertNotIn("2011", n("Il peut entrer, selon l'article 533 (version consolidée du 26 octobre 2011)."))

    def test_correct_answer_with_attribution_is_verified(self):
        # rejetée à tort avant le correctif (implication 0,455 à cause de « du CONTEXTE »)
        r = self.check("La période d'essai pour les cadres et assimilés est fixée à trois mois selon "
                       "l'article 14 du CONTEXTE.", [14, 502, 13, 80, 501])
        self.assertEqual(r.decision, "ok")

    def test_invented_purpose_is_not_verified_even_alone(self):
        # implication 0,69 face à l'article 235 : sous l'ancien seuil (0,5), elle passait
        r = self.check("Selon le Code du travail marocain, le congé annuel payé peut être utilisé pour "
                       "compenser la perte de temps due aux absences professionnelles.", [240, 232, 231, 238, 235])
        self.assertEqual(r.decision, "rejet")

    def test_values_from_the_question_are_not_legal_values(self):
        from verify_claims import split_units
        units, _ = split_units("Un salarié de 17 ans a-t-il droit à plus de congé ? (article 231)\n"
                               "Il a droit à un congé après six mois de service continu.")
        self.assertFalse(units[0].is_claim)            # reprise de la question
        r = self.check("Un salarié de 17 ans a droit au congé annuel payé après six mois de service continu "
                       "dans la même entreprise ou chez le même employeur.", [231],
                       question="Un salarié de 17 ans a-t-il droit à plus de congé ?")
        self.assertNotEqual(r.reason, "chiffre_non_justifie")
        r2 = self.check("Un salarié de 17 ans a droit au congé annuel payé après six mois de service continu "
                        "dans la même entreprise ou chez le même employeur.", [231])
        self.assertEqual(r2.reason, "chiffre_non_justifie")   # sans la question, 17 ans n'a pas de source

    def test_list_items_keep_their_heading(self):
        from verify_claims import article_windows
        ws = article_windows(ARTICLES[274])
        self.assertTrue(any("Mariage" in w and "du salarié : quatre jours" in w for w in ws))

    def test_meta_sentence_is_not_a_claim(self):
        from verify_claims import split_units
        units, _ = split_units("Ces affirmations sont tirées du CONTEXTE.")
        self.assertFalse(units[0].is_claim)


if __name__ == "__main__":
    unittest.main()
