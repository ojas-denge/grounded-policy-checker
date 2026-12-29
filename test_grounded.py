import unittest

from grounded import GroundedChecker


class GroundedCheckerTests(unittest.TestCase):
    def setUp(self):
        self.checker = GroundedChecker()

    def test_exact_policy_sentence_is_supported_with_trace(self):
        out = self.checker.check(
            "Returns are accepted within 30 days.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "supported")
        self.assertEqual(out.evidence_sufficiency, "sufficient")
        self.assertEqual(out.evidence[0].id, "P1")
        self.assertEqual(out.evidence[0].text, "Returns are accepted within 30 days.")

    def test_unrelated_invention_is_not_established_not_false(self):
        out = self.checker.check(
            "Returns are accepted within 30 days.",
            "Shipping is always free.",
        )[0]
        self.assertEqual(out.verdict, "not_established")
        self.assertEqual(out.evidence_sufficiency, "insufficient")
        self.assertEqual(out.evidence, ())

    def test_empty_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.checker.check("   ", "A claim.")
        with self.assertRaises(ValueError):
            self.checker.check("A policy sentence.", "\n")

    def test_default_checker_runs_without_any_nli_adapter(self):
        result = GroundedChecker().check(
            "Refunds are issued to the card originally charged.",
            "Refunds are issued to the card originally charged.",
        )[0]
        self.assertEqual(result.verdict, "supported")

    def test_mixed_answer_reports_each_sentence_separately(self):
        out = self.checker.check(
            "Returns are accepted within 30 days. Refunds go to the original payment method.",
            "Returns are accepted within 30 days. Shipping is always free.",
        )
        self.assertEqual([item.verdict for item in out], ["supported", "not_established"])

    def test_direct_polarity_conflict_is_contradicted(self):
        out = self.checker.check(
            "Opened items are not eligible for return.",
            "Opened items are eligible for return.",
        )[0]
        self.assertEqual(out.verdict, "contradicted")
        self.assertEqual(out.evidence_sufficiency, "conflicting")

    def test_temporal_negation_is_not_misread_as_direct_polarity_conflict(self):
        out = self.checker.check(
            "Returns are accepted within 30 days.",
            "Returns are not accepted after 30 days.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")

    def test_omitted_condition_blocks_support(self):
        out = self.checker.check(
            "Returns are accepted within 30 days if the item is unused.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")
        self.assertEqual(out.evidence_sufficiency, "ambiguous")

    def test_unresolved_restrictive_policy_unit_blocks_exact_support(self):
        out = self.checker.check(
            "Returns are accepted within 30 days. Returns are accepted within 30 days if the item is unused.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")
        self.assertEqual({e.relation for e in out.evidence}, {"supports", "inconclusive"})

    def test_different_upper_bounds_are_not_assumed_contradictory(self):
        out = self.checker.check(
            "Refunds are processed within 7 business days.",
            "Refunds are processed within 5 business days.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")
        self.assertNotEqual(out.verdict, "contradicted")

    def test_exception_text_is_preserved_and_not_silently_ignored(self):
        out = self.checker.check(
            "Except opened items, returns are accepted within 30 days.",
            "Opened items returns are accepted within 30 days.",
        )[0]
        self.assertNotEqual(out.verdict, "supported")
        self.assertTrue(out.evidence)
        self.assertIn("except", out.evidence[0].text.casefold())

    def test_compound_sentence_is_split_into_two_traceable_claims(self):
        out = self.checker.check(
            "Returns are accepted within 30 days.",
            "Returns are accepted within 30 days, and shipping is always free.",
        )
        self.assertEqual([item.verdict for item in out], ["supported", "not_established"])
        self.assertEqual(out[0].claim.decomposition_status, "atomic_split")
        self.assertEqual(out[0].claim.parent_text, "Returns are accepted within 30 days, and shipping is always free.")

    def test_qualifier_stays_with_its_clause_during_split(self):
        out = self.checker.check(
            "Returns are accepted within 30 days if the item is unused. Refunds are issued to the original method.",
            "Returns are accepted within 30 days if the item is unused, and refunds are issued to the original method.",
        )
        self.assertEqual([item.verdict for item in out], ["supported", "supported"])
        self.assertTrue(out[0].claim.qualifiers)

    def test_shared_subject_fragment_is_not_split_as_an_independent_claim(self):
        out = self.checker.check(
            "The company includes shipping and accepts returns.",
            "The company includes shipping, and accepts returns.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")
        self.assertEqual(out.claim.decomposition_status, "compound_unresolved")

    def test_disjoint_explicit_bounds_are_contradicted(self):
        out = self.checker.check(
            "Refunds are processed at least 7 days after request.",
            "Refunds are processed within 5 days after request.",
        )[0]
        self.assertEqual(out.verdict, "contradicted")

    def test_separate_exception_blocks_general_support(self):
        out = self.checker.check(
            "Returns are accepted within 30 days. Except for opened items, returns within 30 days are not accepted.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertNotEqual(out.verdict, "supported")

    def test_exclusion_language_is_detected_as_policy_exception(self):
        out = self.checker.check(
            "Refunds are issued to the original card. Gift cards are excluded from refunds.",
            "Refunds are issued to the original card.",
        )[0]
        self.assertNotEqual(out.verdict, "supported")

    def test_unresolved_exception_is_not_resolved_by_unrelated_qualifier(self):
        out = self.checker.check(
            "Returns are accepted within 30 days if the item is unused. Except for opened items, returns are not accepted.",
            "Returns are accepted within 30 days if the item is unused.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")

    def test_irrelevant_unresolved_unit_does_not_block_support(self):
        out = self.checker.check(
            "Returns are accepted within 30 days. Refunds are processed within 7 business days.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "supported")

    def test_scoped_policy_without_matching_answer_scope_needs_review(self):
        out = self.checker.check(
            "# International orders\nReturns are accepted within 30 days.",
            "Returns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")

    def test_matching_policy_scope_allows_surface_support(self):
        out = self.checker.check(
            "# International orders\nReturns are accepted within 30 days.",
            "# International orders\nReturns are accepted within 30 days.",
        )[0]
        self.assertEqual(out.verdict, "supported")

    def test_scope_mismatch_prevents_false_contradiction(self):
        out = self.checker.check(
            "# International orders\nOpened items are not eligible for return.",
            "# Domestic orders\nOpened items are eligible for return.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")

    def test_experimental_nli_is_reported_but_does_not_change_verdict(self):
        class FakeNLI:
            def compare(self, premise, hypothesis):
                return "entailment", 0.99

        out = GroundedChecker(FakeNLI()).check(
            "Returns are accepted within 30 days.",
            "Unused goods may be returned in one month.",
        )[0]
        self.assertEqual(out.verdict, "needs_review")
        self.assertTrue(any("experimental_nli" in e.checks for e in out.evidence))

    def test_experimental_nli_cannot_override_rule_contradiction(self):
        class FakeNLI:
            def compare(self, premise, hypothesis):
                return "entailment", 0.99

        out = GroundedChecker(FakeNLI()).check(
            "Opened items are not eligible for return.",
            "Opened items are eligible for return.",
        )[0]
        self.assertEqual(out.verdict, "contradicted")


if __name__ == "__main__":
    unittest.main()
