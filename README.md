# Grounded policy checker

A small, conservative CLI that checks answer sentences against a policy text and returns a verdict with source evidence. It uses Python's standard library and makes no API calls.

## Run

Requires Python 3.10 or newer. The checker uses only the Python standard library; no package install, model download, API key, or network access is needed.

Clone the repository, enter its directory, then run the commands below. On Windows, use PowerShell; on macOS or Linux, replace the example input paths with `examples/supported/reference.txt` and `examples/supported/answer.txt`.

```powershell
git clone https://github.com/ojas-denge/grounded-policy-checker.git
cd grounded-policy-checker
python grounded.py --reference examples\supported\reference.txt --answer examples\supported\answer.txt
python -m unittest -v
python evaluate.py dev
python evaluate.py heldout
```

The CLI emits versioned JSON. Each result includes the original claim span, recognized constraints, verdict, evidence sufficiency, source evidence spans, rule checks, and a plain reason. Empty reference or answer files are rejected.

## Verdicts

- `supported`: one evidence unit matches under the narrow surface rule and preserves recognized constraints.
- `contradicted`: the same material terms have explicitly opposite polarity.
- `not_established`: the configured lexical retrieval found no candidate evidence in the supplied text. This is a document-evidence judgment, not a claim that the statement is false; a paraphrased passage may still be missed and require a richer retrieval adapter.
- `needs_review`: candidate text exists but scope, qualifiers, a compound sentence, or constraint meaning prevents a safe decision.

The checker resolves scope and exception cues before checking direct conflicts, then checks conflicts before support. A material unresolved candidate—such as a same-topic condition, exception, scope mismatch, or changed constraint—blocks `supported`; unrelated unresolved passages do not. A changed numeric bound is not automatically a contradiction: “within 5 days” and “within 7 days” may both be true. Disjoint explicit bounds such as “within 5 days” versus “at least 7 days” can be flagged as contradictory when the matched fact and units align. Conditions and exception phrases are retained and can force review. Markdown section scope is also preserved; if a claim has no matching section context, the checker abstains.

## Examples and evaluation

The `examples` directory has supported, not-established, and mixed cases. The unit suite also checks polarity conflicts, omitted conditions, differing bounds, exception handling, compound claims, scope, unresolved evidence aggregation, and the experimental NLI hook. `eval/dev.json` and `eval/heldout.json` are separate fixtures; run them with `evaluate.py`.

The held-out file contains 16 cases and 18 claims designed separately from the development examples, across policy scope, exceptions, bounds, modalities, qualifiers, relation changes, unrelated claims, unresolved evidence aggregation, and mixed answers. It is still authored and too small to estimate general accuracy. Before making a broader reliability claim, grow it with independently labeled policy/answer pairs, split by policy document or template, and report false-supported rate together with decisive coverage and review rate. A small hand-authored suite demonstrates behavior, not generalization.

## Limits

- Claims are sentence-level, with a narrow splitter for comma-linked independent clauses whose subject and predicate are both explicit. Other compound sentences are preserved as one claim and sent to review.
- Support uses a narrow surface-exact rule. Paraphrases generally need review even when a person would understand them.
- Constraint recognition is intentionally small and English-specific. It is not a complete parser for time, units, scope, or policy logic.
- Sentence boundaries use punctuation and newlines; abbreviations and decimal numbers can be segmented incorrectly.
- Exception phrases are detected conservatively. Complex precedence or cross-section exceptions require review.
- No candidate evidence means `not_established`, not `off_topic` and not “false.”

An optional `SemanticAdapter` interface can attach experimental NLI diagnostics to candidate evidence. Those diagnostics never alter the rule-engine verdict. No NLI model is bundled or downloaded.

## One thing I would change

I would add a labeled paraphrase suite and evaluate a local NLI adapter against it. I would only let it increase automatic support coverage if held-out tests show that false-supported results stay acceptably low.

## Future scope

This version is intentionally a small, deterministic baseline. It demonstrates evidence-linked, claim-level verdicts and conservative review routing; it does not solve general semantic policy verification.

Known gaps and a practical next step for each:

- **Paraphrases:** support currently requires a narrow surface match, so valid rewordings often go to review. Add a local NLI adapter as an optional experiment, using retrieved policy passages as premises and answer claims as hypotheses. Keep the current rule checks as guards.
- **Compound claims:** a small set of comma-linked independent clauses can be separated. Other coordination patterns are kept intact and sent to review because splitting them can detach conditions or change meaning. Expand parsing only alongside tests for shared subjects, qualifiers, and exceptions.
- **Exceptions and scope:** the checker recognizes some exception cues and Markdown heading scopes, then abstains when applicability is uncertain. It does not resolve complex precedence, implied customer context, or rules spread across distant sections. A next version should model policy scope and exception links explicitly and add cross-section cases.
- **Evidence retrieval:** retrieval is lexical, so a relevant passage with very different wording may not be considered. Semantic retrieval can improve candidate recall, but retrieval similarity must not count as support; NLI or a stricter verifier must assess the candidate separately.
- **Language and constraint coverage:** quantity, modality, negation, and qualifier parsing is small and English-specific. Broader coverage needs a labeled set for units, dates, bounds, relations, and scope before adding rules.

We left NLI out of this submission because the brief is time-boxed to about 60 minutes. A local model brings additional dependencies, a model download, more setup, and a threshold/evaluation problem. Adding it without time to test false supports would make the demo look broader without making its claims more defensible.

A sensible follow-up is to build a varied paraphrase and hard-negative set, keep development and held-out cases separate by policy source, then compare an opt-in local NLI adapter with the deterministic baseline. Report false-supported rate and decisive coverage together. Let the adapter increase automatic `supported` verdicts only if held-out results preserve the chosen false-support limit; otherwise leave those cases in `needs_review`. This can improve paraphrase coverage, but it cannot eliminate semantic mistakes or replace evaluation on representative policies.
