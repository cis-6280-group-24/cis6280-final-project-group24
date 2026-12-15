# Overnight experiment report

Selected: **policy**

Official mean peak boxes: 2.288889

Official compute ratio: 0.1900 — PASS

See analysis/official-900 and official-seed-* for CSV/JSON/PNG/Markdown; analysis/experiment-A* and experiment-B for controlled comparisons. Development and official evidence are separate.

selected.json freezes the checkpoint hash and inference configuration for future held-out evaluation. No future held-out command is guessed or executed.

Historical development identities are retrospective, not launch-time cryptographic proof; historical timing relies on the supplied GPU0/workers10 command. New runs record both before launch. All official baseline reuse requires contemporaneous launch hashes and matching GPU UUID/workers.

The combined 128 scenes include the original selection set and are not an independent final test. Official validation includes development scenes; it is not instructor-held-out evaluation.

Intervals are scene-cluster bootstrap intervals; no multiplicity correction is claimed.

Exact new commands: reproduce.sh. Existing official commands/provenance: paths in reference-*.json and their source launches/*/command.sh. Model identities: protocol.json.


Final selection update: sequential + released selected by the user on December 14 after the additional full validation runs. See final-selection.json. The policy-only selection above is the historical overnight decision, not the final submission choice.
