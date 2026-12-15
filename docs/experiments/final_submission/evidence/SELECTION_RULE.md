# Frozen before confirmation

{
  "version": 1,
  "bootstrap_seed": 6280,
  "bootstrap_reps": 10000,
  "compute_limit": 3.0,
  "minimum_gain": 0.1,
  "confidence": 0.95,
  "teacher": "Require positive gains on BOTH subsets, combined gain >=0.10 and paired CI lower bound >0 versus sequential/released.",
  "sequential": "Require positive gains on BOTH subsets, combined gain >=0.10 and paired CI lower bound >0 versus original/released.",
  "policy": "Keep the planner only if the same evidence thresholds hold versus s4a policy-only; otherwise choose eligible policy-only.",
  "exclusion": "Verified artifacts/configuration required. Compute ratio <=3 on EACH subset and combined; confirmation and official timing must match physical GPU and 10 workers.",
  "fallback": "If comparator is ineligible, choose the highest combined mean among eligible non-teacher choices; teacher still requires its direct evidence test. Exact ties prefer policy, then original, then sequential/released.",
  "teacher_step": 5000,
  "note": "Development timing provenance is retrospective (user command: GPU0, 10 workers). Confirmation/final provenance is recorded before execution. No significance claims from summary-only data."
}
