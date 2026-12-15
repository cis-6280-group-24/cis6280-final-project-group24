# Frozen-model stacking diagnostics

**UNTRAINED RANDOM FIXTURE: software test only; no scientific conclusions.**

Collected 1 states; evaluated 1; pending 0 (including 0 failures). Failed states are excluded, never assigned zero error.

These are fixed-horizon, open-loop candidate diagnostics, not a closed-loop success benchmark. Oracles see only the sampled candidate set. They never control the baseline.

## Coverage and uncertainty

Each table entry averages states and policy seeds within a scene, then gives each scene equal weight. The 95% percentile interval resamples whole scenes (1,000 bootstrap draws, seed 0). One-scene intervals are undefined. Intervals are descriptive and can be unreliable for few scenes.

| Future blocks | Initial boxes | States | Scenes | Final MSE | Goal agreement | Task agreement | Goal regret | Task regret | Improving fraction |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0 | 1 | 1 | 0.08322 | 0 | 1 | 6.032e-05 | 0 | 0 |

Observed categories: [0]. Missing categories are not inferred.

## What the measurements mean

- Prediction MSE averages latent features; final MSE uses only the last future block. The horizon curve uses the observation after each five-action block.
- Goal distances use the baseline squared L2 sum to the active subgoal. Goal regret is actual distance of the model choice minus the smallest actual distance.
- Task oracle maximizes final connected-tower count. Task regret is the best final count minus the model choice's final count. Peak count, height in meters, and loss of initial members are recorded separately.
- Agreement accepts any tied oracle optimum (atol=1e-6, rtol=1e-5); indices retain first-index argmin/argmax for audit. Model tie sets and optimum-set overlaps are also saved: selected-action disagreement inside a predicted tie is not a strict ranking reversal. Spearman correlation uses average ranks; constant rankings are undefined. Task ties can be common.
- Improving fraction counts candidates whose final tower count exceeds the initial count. It measures availability within this sample, not intrinsic policy capability.
- Count loss is any drop below the initial current count. It can include deliberate unstacking or transient contact and is not a validated collapse label. Counts and heights are instantaneous simulator support metrics, not terminal stability scores.

## Evidence for the three hypotheses

- Horizon 2: insufficient observed height categories to compare H1/H2/H3.

H1 is supported by higher prediction error together with worse goal ranking/agreement at matched horizons; stable or decreasing errors weigh against it. H2 is supported by fewer improving candidates and low best-available task outcomes; plentiful useful candidates weigh against candidate scarcity. H3 is supported by good predicted/actual goal agreement together with poor physical outcomes and disjoint goal/task oracle sets; overlap and good physical outcomes weigh against it. These patterns can coexist and do not identify a primary cause.

Selection favors the first qualifying states spaced by the collection interval, with a quota per scene/seed/height. Rare tall states therefore come from successful survivor scenes. Height, scene difficulty, subgoal, and episode time can be confounded. Inspect scene IDs, step, goal index, tie sets and within-scene comparisons before causal claims. Bootstrap intervals describe variability, not those biases.

A short horizon may offer no opportunity to complete a placement. Compare heights only at identical horizons and candidate budgets; inspect the per-step curve separately. The baseline predicts un-clipped normalized proposals, while the simulator executes clipped raw actions. This preserves baseline behavior, but saturation contributes to prediction error.

## Artifacts

states.csv and candidates.csv are the flat audit tables; summary.json contains intervals and coverage. states/*.npz contain replay and model inputs; traces/*.npz contain candidate latent and physical trajectories. See SCHEMA.md in the source folder for shapes and definitions.
