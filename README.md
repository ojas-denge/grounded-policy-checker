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

The checker resolves scope and exception cues before checking direct conflicts, then checks conflicts before support. A changed numeric bound is not automatically a contradiction: “within 5 days” and “within 7 days” may both be true. Disjoint explicit bounds such as “within 5 days” versus “at least 7 days” can be flagged as contradictory when the matched fact and units align. Conditions and exception phrases are retained and can force review. Markdown section scope is also preserved; if a claim has no matching section context, the checker abstains.

## Examples and evaluation

The `examples` directory has supported, not-established, and mixed cases. The unit suite also checks polarity conflicts, omitted conditions, differing bounds, exception handling, compound claims, scope, and the experimental NLI hook. `eval/dev.json` and `eval/heldout.json` are separate fixtures; run them with `evaluate.py`.

The held-out file contains 14 cases and 16 claims designed separately from the development examples, across policy scope, exceptions, bounds, modalities, qualifiers, relation changes, unrelated claims, and mixed answers. It is still authored and too small to estimate general accuracy. Before making a broader reliability claim, grow it with independently labeled policy/answer pairs, split by policy document or template, and report false-supported rate together with decisive coverage and review rate. A small hand-authored suite demonstrates behavior, not generalization.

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
