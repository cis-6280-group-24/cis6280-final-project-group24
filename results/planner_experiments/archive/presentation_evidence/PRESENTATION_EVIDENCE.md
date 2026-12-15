# CIS 6280 Group 24 ? presentation evidence

Audit date: 2026-11-29 (America/New_York). This is an evidence package, not slides.
No new inference, sampling, simulation, training or experiment evaluation was performed.
New plots/tables are offline transformations of saved artifacts. Existing files, branches and
results were preserved; no commits or pushes. No weights, raw simulation archives or videos included.

## Research question and main findings

Is poor stacking caused by world-model error, limited policy proposals, or objectives that rank
visual similarity rather than useful physical outcomes? Which planner-only changes help?

Prediction error increases with sampled stack height, but latent ranking remains strong and
8-second physical outcomes mostly tie. Near-release sampling exposes progress; longer task
windows expose delayed count loss. Contact logging reveals that one apparent loss is touching
an otherwise supported box. Action-space MPPI underperformed in reported held-out tests;
32 policy candidates helped in a single-seed report; sequential scoring changed decisions but
regressed in a five-scene smoke benchmark. These are distinct evidence cohorts, not one benchmark.

## Scope, evidence levels and inventory

11 completed empirical studies/analyses are identified, including one one-scene demonstration
and one four-configuration sweep. Several requested prediction/ranking/oracle topics are metrics
of the SAME diagnostic pilot, not separate experiments. Software validation and proposals are separate.
A = saved local numerical artifacts plus implementation; B = committed report/code without original
run JSONs; D = saved notebook outputs. Missing values are unavailable, not estimated.

Source shorthand `results/` means `assignment/training/planning/sarah/experiments/results/`.
Numerical CSVs are in `key_data/`, figures in `figures/`. Exact source hashes are in source_provenance.csv.
Inspected repo: sarahholmes916/cis6280-final-project-group24. Read-only remote tip check matched
main1259d34, sarah/world-model-diagnostics037c151 (historical local b5ecbb5),
sarah/extended-task-diagnostics904a49b, sarah/sequential-scoring6cfa6bb, jilu/planner-tuningf919385.
The live MPPI report matched the local Git object. Worktree was initially clean; no branch switching.
Search covered local branches, ignored results, checkpoint evaluation folders, nearby /home/sarah
projects and likely Windows project/download/document locations. No additional project checkout
or MPPI raw-run folder was found. Unshared teammate/Colab files are outside this audit.

| ID | Completed study | Date evidence | Sample | Level / source branch and path |
|---|---|---|---|---|
| E01 | Baseline notebook demonstration | saved by Nov11 commit; execution timestamp absent | 1 scene,1 seed,2 episodes | D; jilu/planner-tuning:assignment/planning/colab.ipynb |
| E02 | Pretrained prediction/ranking/oracle pilot | manifest mtime Nov12 UTC | 5 scenes x2 seeds;10 source episodes;25 states;400 candidates | A; sarah/world-model-diagnostics;results/pilot |
| E03 | Early-state window sensitivity | manifest mtime Nov12 UTC | 3 scenes,4 origins,4 states,64 trajectories | A; sarah/extended-task-diagnostics;results/extended_pilot/sensitivity |
| E04 | Near-release state timing | manifest mtime Nov13 UTC | 2 scenes x2 origins;4 states,64 trajectories | A; sarah/extended-task-diagnostics;results/state_timing |
| E05 | Offline trajectory scoring | validation mtime Nov16 UTC | 8 states,128 reused candidates,5 alphas | A; sarah/extended-task-diagnostics;results/trajectory_scoring |
| E06 | Offline failure timeline | evidence mtime Nov16 UTC | 1 state,16 reused candidates | A; sarah/extended-task-diagnostics;results/failure_timeline |
| E07 | Paired continuation | manifest mtime Nov16 UTC | 1 endpoint,1 continuation seed,2 arms | A; sarah/extended-task-diagnostics;results/paired_continuation |
| E08 | Action-MPPI development sweep | report:Nov12 | 8 scenes,8 episodes/config,4 variants plus baseline | B; jilu/planner-tuning:docs/experiments/mppi_report.md |
| E09 | Action-MPPI held-out confirmation | report:Nov12 | 16 scenes x3 seeds;48 pairs/96 episodes | B; same MPPI report |
| E10 | 16-vs-32 candidate budget | report:Nov12 | same16 scenes,seed0,16 pairs;baseline reused | B; same MPPI report |
| E11 | Sequential subgoal scoring | Nov17 commit/artifacts | 5 scenes,seed0,5 pairs/10 episodes | A; sarah/sequential-scoring;results/sequential_subgoals_v1 |

Dates above are 2026. File mtimes can change during copying/reporting and are not verified run dates.
MPPI was a parallel team thread, not a consequence of later Sarah failure analysis. E03 reused E02;
E04 changed state selection after uninformative windows; E05 reused E03/E04 outcomes; E06 investigated
the remaining delayed regret; E07 completed the E06 recommendation. Sequential differs from E05.
Do not add reused candidate sets or baseline episodes as independent new observations.

## Metric dictionary and common protocol

**Peak stacked boxes:** Stage5 max info['placed'] over the episode. **Instantaneous connected count:**
current hands-free connected tower; touching a supported object can exclude it. **Counted height:**
height of that counted component in metres, not all object positions. **Object center z:** separate
pose measurement. **Initial-member retention:** only objects in the initial saved tower, not later
additions. **Support retention:** recorded physical support edges. **Final stable stacking:** requires
persistence/contact/pose evidence; neither peak nor one terminal count establishes it. These are NOT
interchangeable. Grasp rate indicates any qualifying grasp in an episode, not its timing or quality.

Sarah uses frozen checkpoints `checkpoints/policy/df-smwm-c1-sigma04/policy.pt`,
`checkpoints/jepa/smwm-c3/model.pt`, and `dataset/goals/scripted-val300-every80/goals.npz`.
Policy SHA256: 8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3.
World model SHA256: 26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa.
Goals SHA256: 806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965.
192-D latents;5 controls/block;0.1s/control;0.5s/block. Defaults16 candidates,generate16=8s,
execute1,n_steps10,lag0,tau.25. Stage5 limit1795 controls=179.5s,target4,terminate_on_ground=false.
Episode RNG seed = scene_seed + 1,000,000*sample_seed. See protocol_records.csv for exact commands.

$$D_i=\|\hat z_{i,H}-g_m\|^2,\quad i^*=\arg\min_iD_i,$$
$$\mathrm{MSE}_i(t)=\frac1{192}\|\hat z_{i,t}-z_{i,t}\|^2,$$
$$R_g=\|z_{i^*,H}-g_m\|^2-\min_i\|z_{i,H}-g_m\|^2,$$
$$R_{task}(T)=\max_i C_i(T)-C_{i^*}(T).$$

The goal oracle minimizes actual8s goal distance; task oracle maximizes final connected count at T.
Goal distance sums coordinates; MSE averages them. Oracle agreement permits ties. Code uses
isclose atol1e-6/rtol1e-5 for ties, exact extrema for regrets and average tied ranks for correlations;
constant ranks are undefined. E02 first averages within scene/height then equally over scenes:
SD of scene means;95%CI from1000 scene-mean bootstrap resamples,seed0. Single-scene SD/CI unavailable.
E03/E04 are state-weighted selected cohorts. Jilu compare_evals.py bootstraps paired EPISODE
differences (10000 draws,seed0 default), not scene-clustered repeated seeds. Keep these estimators distinct.

## E01 ? notebook demonstration

Question: does visual goal selection help the example scene? Scene100038,RNG seed100038 for both
(equivalent Stage5 policy seed0),2 episodes,full1795 horizon,generate16,execute1;planner16 candidates,
tau.25. Released model names above, val100 goals, no recorded checkpoint hashes. Saved Colab TeslaT4
output: policy-only peak1/grasp1/4.6min;planner peak2/grasp1/5.2min, including video writing.
This is a demonstration, not a multi-scene estimate. The notebook's300-scene reference table is
assignment-provided, NOT a Group24 run. Existing videos yielded three frames/arm and an existing
goal-image figure. Planner video bottom half is the goal, not a second observation.

## E02 ? initial prediction, ranking and oracle pilot

Hypotheses: taller stacks are harder to predict; policy proposals may lack useful actions; latent-goal
scores may not align with physical outcomes. Baseline CLOSED-LOOP collection saves earliest qualifying
state per count/scene/seed. Policy generates16 candidates; EACH full8s candidate is evaluated OPEN-LOOP
from an exact restored state. This is candidate diagnosis, not deployment of a new planner.
Scenes100035,100038,100057,100060,100069;policy seeds0,2;10 source episodes;25 states;400 candidates.
Count0/1/2/3 groups have10/10/4/1 states and160/160/64/16 candidates;no count4 sample.
Runtime3326.670s(55m27s),RTX5090,one worker. Detailed tables below are scene-weighted.

24/25 task sets are all-tied. In the3-box state15 candidates end3,one ends2. No candidate improves
peak or final count. A1-box candidate temporarily loses count and recovers. Task agreement100% and
regret0 mostly reflect ties. Final error increases descriptively; goal ranks do not decline monotonically.
Tall states are selected successful scenes (2 scenes at count2,1 at count3), confounding count,phase,
scene and success. Evidence motivates better evaluation/state selection, not immediate retraining.
All IDs,rankings,ties,per-step errors are preserved in pilot CSVs and the numerical appendix.

## E03/E04 ? longer physical windows and release-state selection

E03 asks if8s is too short. Four states: s100035-r0-t00250(count1),s100035-r2-t01110(3),
s100038-r0-t00645(2),s100057-r0-t00255(1). Three scenes,four origins,policy seeds0/2 not fully crossed.
Same16 original candidates/state run once to24s and measured at8/16/24s:64 trajectories,not192 runs.
After8s fixed actions, LatentPolicyAgent continues closed-loop every.5s WITHOUT WM scoring.
Prediction remains8s. Runtime594.528s,2 workers. Only1/4 informative at all windows,0 improving
candidates. No window meets50% heuristic;32s was not run automatically.

E04 samples1.0?1.4s before observed hands-free count gain. Objects already have tower support and
hand contact: near-release states, not generic unbiased attempts. Four new states,two scenes100035/
100038 x source seeds0/2,initial counts1,2,1,1. New candidate sampling root20261113;continuation root
20261112. Original early proposals retain historical episode RNG, so cohorts are not identical-noise
matched interventions. State/history replay verified exactly.64 new candidate trajectories to24s,
8s model predictions,policy-only continuation. Collection210.691s,evaluation567.321s. Early cohort reused.
Three transitions have fewer than5 post-release observations (right-censored). Initial scan failed
on this limitation; resumed with explicit censoring. Completed rollout evaluation had no failures.

Early improvements0/64 at every window,decreases1/64. Release improvements61/64,60/64,58/64;
decreases1/64,2/64,3/64;initial-member losses1/64,2/64,4/64 at8/16/24s. All4 release states have an
improving candidate. Relative to8s,2 candidates worsen at16s,4 at24s;none improves further.
Longer windows reveal delayed retention/contact differences, not additional successful placements.
16s is shortest with2/4 informative states;50% is a practical heuristic, not statistical significance.
At24s task agreement3/4 overall,2/3 informative;mean regret.25 is candidate5's one-box regret.
Early vs release final8s MSE .009214/.019188;meanMSE .010140/.015553;goal agreement25%/50%;
goal regret1.203956/2.417820;rank correlation .954412/.943382. Higher error did not imply lower agreement.
Hindsight,scene,height,phase and sampling confound the cohort comparison. A gain can be release of
an already-supported object, not stable new placement. Exact IDs/windows/rank changes are appended.

## E05 ? offline trajectory-wide scoring

Hypothesis: whole-trajectory goal distance improves task selection over terminal-only distance.

$$J_i(\alpha)=\alpha\|\hat z_{i,H}-g\|^2+(1-\alpha)\frac1H\sum_{t=1}^{H}\|\hat z_{i,t}-g\|^2,
\qquad\alpha\in\{0,.25,.5,.75,1\}.$$

Alpha1 is baseline;alpha0 averages16 future blocks,excluding current observation. Eight unchanged
early/release states,128 candidates,original goals/histories/checkpoints and8/16/24s outcomes.
Four missing prediction arrays recovered in four WM batches in the ORIGINAL study, no policy
resampling or simulation. Eight terminal-score vectors match exactly(max error0;rtol=atol1e-6).
Saved processing runtime3.441s,not simulator runtime. Three scenes100035/100038/100057,five unique
scene/policy origins;120 state/alpha/window rows are not120 experiments. OFFLINE, not closed-loop.
Selections change4/3/1/0/0 of8 states for alpha0/.25/.5/.75/1. All task outcomes tie baseline at
all windows;mean regret0/0/.125 at8/16/24s for every alpha. All retain candidate5 in the known case:
terminal28.497658,mean24.406776,counts2/2/1,regrets0/0/1. Extensive ties limit conclusions; this
specific blend showed no benefit here, not proof that all trajectory scoring is ineffective.


## E06 ? candidate5, candidate14 and retaining alternatives

State s100038-r0-t00630-timing:scene100038,source policy seed0,step630,initial count1.
Sixteen saved candidates,8s open-loop then policy-only continuation to24s. Retrospectively selected
because baseline candidate5 has one-box regret at24s despite being actual8s goal oracle.
**Correction:** candidate14 is NOT a retaining reference. It ends0. The14 retaining candidate IDs
are0,1,2,3,4,6,7,8,9,10,11,12,13,15. Candidate13 is included as one retaining example.

Candidate5 acquires count2 at1.4s,holds through21.2s,and drops to1 at21.3s:observable interval
(21.2,21.3],not a known finer instant. It retains its one original member throughout. Candidate14
acquires2 at1.2s,drops to1 at13.2s,toggles0/1 at17.6/17.7s,and remains0 from17.9s;initial-member
retention is then0. Candidate14's contact/pose trace is unavailable, so a physical cause is unknown.

Candidate5 meanMSE .01901482 is LOWER than all14 retaining alternatives(.02077570?.03350299).
It has lowest predicted terminal distance28.497659 and actual terminal41.730912 among16.
Prediction error/optimism exists, but neither unusual mean error nor a wrong actual8s goal ranking
explains the later count loss. Per-half-second MSE and goal distances are in failure_latent_curves.csv;
curves end8s because later latent observations were not saved. All16 candidates have count2 at8s.

Candidate5 counted height stays about.109983m from8?21.2s,then.055616m. This is counted-component
height, not complete object motion. During20?21.2s commandRMS .06270 and action-changeRMS .04800
lie in retaining ranges .02399?.16733 and .01449?.22482. Loss-step values .04743/.03318 also overlap.
Its8?16s RMS .114672 barely exceeds comparator max.114518,not a validated warning signal.
No earlier warning in count,counted height or original-member retention. RMS commands are not
forces or velocities; no causation follows. Offline arithmetic runtime .071s. Detailed comparison,
events and original numeric precision are in the appendix and key CSVs.

## E07 ? paired continuation and physical interpretation

Question: does unchanged WM replanning preserve the tower better, and is a count drop a fall?
One candidate5 endpoint,source scene100038/policy origin0,continuation seed9075905339202204667.
Force identical first8s actions;restore same full MjData snapshot in both arms. Policy arm replays
saved continuation actions exactly without new policy inference;planner arm uses original
GoalPlanningAgent,16 candidates,generate16,execute1,normal real-goal progression.32 planner decisions
from8?24s,512 predicted candidates,not512 physical rollouts. Goal indices7/8. Seed matching does not
imply identical candidate proposals across controllers. Endpoint,first8s latents and old policy traces
all verified exact. Both arms count2 at8/16s and1 at24s. Drops21.3s(policy),22.4s(planner),a1.1s delay
without better terminal count. Runtime33.495s total;policy replay .289s;planner continuation13.870s.

Policy upper object2 receives4 hand contacts at21.3s;support from base object1 remains throughout.
Center z .082468?.082786m at loss,.081760m at24s;no upper ground contact. This supports **hand-contact
exclusion from the hands-free count, not a fall**. Planner receives2 contacts at22.4s while supported;
support edge disappears23.2s and z rises to.099341m at24s with persistent hand contact. Consistent
with manipulation/lifting, not proof of intent;no ground contact. Neither count-drop instant shows
a collapse. This resolves candidate5 uncertainty but does not establish candidate14's cause or
population-level controller quality. See contact/support timeline CSV and figures.

## E08?E10 ? action-space MPPI and more policy candidates

Hypothesis: refining action chunks to reduce model goal cost improves stacking;compare with extra
unmodified policy samples at similar compute. Report dateNov12 00:30?07:06,RTX4060 Laptop,wmgym,
bf16,experiment commit519abf3. Later tipf919385 adds policy_amp/noise-space code;not evidence those
features were enabled in the reported run. Exact checkpoint hashes,raw commands/logs/per-episode
JSONs unavailable. Released model identity is reported/inferred from project,not independently
hash-verified. Stage5 horizon1795 is evaluator default;without commands an override cannot be ruled
out. Generate16,execute1,tau.25 are documented. Method code was inspected directly,not run.

Normalized action cost:

$$c(U)=\frac{\|\hat z_H-g_m\|^2+w_{traj}\frac1H\sum_t\|\hat z_t-g_m\|^2+
 w_{next}\|\hat z_H-g_{m+1}\|^2}{\max(q_m,10^{-6})}
 +\beta\min_p\operatorname{mean}_{t,a}(U-U_p)^2.$$

Defaults16 policy proposals,warm previous plan,2 iterations x32 perturbations,sigma.3,decay.5,
smoothing4 blocks,lambda.1,beta.1,w_traj=w_next=0,select=mean. Perturbations clamp to raw[-1,1]
through action normalization. Costs center by minimum and divide by sample SD(floor1e-6):

$$w_j=\frac{\exp(-\tilde c_j/\lambda)}{\sum_l\exp(-\tilde c_l/\lambda)},\qquad
U_{nom}=\sum_jw_jU_j.$$

Plain English: perturb promising chunks, average toward lower costs,execute first block,replan.
Weighted mean is not necessarily an original policy output. Code warm-tail uses prior[0],despite
a docstring saying best policy sample. First decision evaluates16 priors+2x33 iteration candidates
+1 final mean=83 model candidates;with warm plan84(code-derived,not logged totals).

**Development E08:**8 scenes,8 episodes/config;four variants plus baseline. Baseline mean1.25;
defaults1.125;select=best1.00 with2 zero-box episodes;conservative sigma.1/beta1.0 mean1.00 with3
zero-box episodes;execute2 difference?.50 with CI[?.88,?.13]. If paired reference is1.25,execute2
mean would arithmetically be.75,but no independent saved mean verifies this. Exact development
IDs,policy seed and complete configs missing. Selection rule was reportedly fixed before last
dev result;original log unavailable to verify. One development study,not four independent confirmations.

**Held-out E09:**16 validation scenes starting100086,not used in tuning per report,policy seeds0/2/3,
48 paired episodes(96 method executions). Baseline mean1.417 vs MPPI.938;delta?.479,reported95%CI
[?.812,?.146],11 wins/12 ties/25 losses,1.72x planning time. Rates/metrics in appendix.

**Budget E10:**same16 held-out scenes,seed0 only;16 new32-candidate episodes versus existing baseline.
Mean1.625 vs1.062;delta+.56,CI[+.13,+1.00],10 wins/3 ties/3 losses,1.75x planning time.
Do NOT compare1.625 with three-seed1.417. MPPI seed0 comparison .875 vs1.062,delta?.19,
CI[?.69,+.31],5 wins/5 ties/6 losses,1.71x. Single-seed MPPI interval includes0.

Held-out count distributions reconstructed from n48 and rounded rates:baseline0/1/2/3/4 counts
6/23/13/5/1;MPPI13/26/8/1/0. These agree with reported zero counts but are reconstructed,not raw
records. Ground-fall episodes0 vs5. Reported subgoal fractions .34?.44 baseline vs .60?.69 MPPI;
seed/aggregation meaning of endpoints unspecified. Per-scene results and SDs unavailable.
Reported paired CI excludes0 under episode bootstrap,not scene-clustered sampling of repeated seeds.

**Mechanism remains hypothetical:** more actual goal progression but fewer boxes is compatible
with objective exploitation. Hand-pose dominance and unreliable off-distribution predictions
were not measured in a matched-state perturbation experiment. Policy outputs are not guaranteed
safe or distribution-preserving. Action-space CEM was not tested. Source report's categorical
causal language is stronger than its located evidence supports.

**Timing inconsistency:**table207/356s per episode versus prose about1.9/3.2min per episode.
Timing scope/concurrency unknown without logs. Preserve both;do not silently reconcile or compare
absolute runtime against Sarah's different GPU. Reported whole-run span is not per-method runtime.

## E11 ? sequential multi-subgoal planner

Hypothesis: recognize predicted arrival at current visual goal,then reward progress toward next.
Subclass preserves baseline sampling,rollout,execution and observed goal_index progression.
For candidate i, d_i,m(t)=squared latent distance; q_m=squared gap from previous goal(initial image
for m0). Arrival A_i is any strict crossing d_i,m(t)<tau*q_m; t_i* is earliest crossing.

$$P_i=\frac{\max(0,d_{i,m+1}(t_i^*)-\min_{t>t_i^*}d_{i,m+1}(t))}{\max(q_{m+1},\epsilon)},$$
$$i^*=\operatorname*{arg\,min}^{lex}_i(-A_i,-P_i,d_{i,m}(H),i).$$

Epsilon=float32 machine epsilon. P=0 without arrival,next goal or later step. Arrivals always
outrank non-arrivals;then progress,then terminal distance,then candidate index. No arrival reduces
to baseline terminal selection over valid trajectories. Final goal retains arrival priority but
has zero next-goal reward. Nonfinite trajectories excluded;all-invalid batch errors. Predicted
arrival NEVER advances actual index;real observations retain baseline progression. No extra
policy or WM calls. One-candidate path retains baseline bypass of rollout.

Five scenes100035/100038/100057/100060/100069,policy seed0,16 candidates,generate16,execute1,tau.25,
identical pretrained files,full1795-step episodes.10 episodes=5 paired comparisons. Each arm1795
planning decisions,28720 predicted candidates,not28720 physical candidate rollouts. On sequential
visited states,341/1795 selections differ from terminal scoring(19%);459/1795 batches predict an
arrival(25.6%). These are same-batch disagreements,not proof both closed-loop arms visit same states.

| Metric | Baseline | Sequential |
|---|---:|---:|
|Mean peak boxes|1.4|1.0|
|At least1|100%|40%|
|At least2|40%|40%|
|At least3|0%|20%|
|At least4|0%|0%|
|Grasp rate|100%|100%|
|Agent.step total seconds|129.8|129.1|
|Evaluation wall seconds|695.9|683.9|

Paired peak difference?.4:scene100035 2?2;100038 2?0;100057 1?0;100060 1?0;100069 1?3.
One win,one tie,three losses. All episodes1795 steps,no evaluation errors,total runner1393.172s
including smoke/startup. Forty-eight unit tests passed,one optional simulator check skipped;
software tests are not scientific evidence. Both pretrained10-control-step integration smokes
passed(6.0/5.1s),excluded from benchmark. No CI supports a general significance claim.

Observed: decisions change but average physical outcome worsens. Any-grasp100% rules out failure
to ever grasp as the distinguishing binary metric,not timing/quality problems. Compute is virtually
identical. Hypotheses: transient threshold arrival can outrank stable near-arrival;best future
instant need not imply retention;model optimism may yield false arrivals;executing only first.5s
can repeatedly promise progress never realized. None establishes cause from episode summaries.
Next targeted investigation:scene100038 first divergent decision,identical candidate set,exact
state/history,arrival/terminal scores and matched actual outcomes. Benchmark stores summaries,
not intermediate snapshots,so locate exact matching data first or perform targeted instrumented
replay later. No such follow-up was found or run here.

Proposed only,NOT implemented/tested: J_i=d_i,m(H)-lambda*P_i with small lambda;or normalized
J_i=d_i,m(H)/max(q_m,epsilon)-lambda*P_i. Reward remains gated after arrival. Raw-distance version
mixes distance units with normalized progress;lambda scale matters. At lambda0 both recover
baseline ordering. Diagnose first rather than run a larger benchmark on current objective.

## Validation, incomplete work and proposals (not counted as completed studies)

- Pretrained smoke:state s100035-r0-t00010,2 candidates,2 future blocks=1s,14.20s. Audit3.951s
  verifies exact checkpoints,proposals,raw actions,context,prior actions,predictions,scores,and
  actual latents AFTER each five-action block. Shapes(2,2,192);software validation only.
- Random-fixture,validated-smoke,validated-workers are software checks,not pretrained scientific runs.
- Extended/state-timing smokes check short continuation/order,not extra scientific samples.
- trajectory_scoring_feasibility is a preparatory inventory superseded by completed recovery;
  reproduction_check regenerates old reports,not new evidence. No tests rerun in this audit.
- NoiseMPPIAgent/policy_amp implemented in f919385 with synthetic tests,but no physical benchmark
  outputs found. Defaults16 prior noises+16 refinements,1 iteration,sigma.5,decay.5,lambda.1,
  select=min,beta0,up to33 policy decodes/replan. x'=sqrt(1-sigma?)x_nom+sigma*epsilon;decode,
  score,weight-average noises and normalize to sqrt(H*125). Selection biases x_nom:the code's
  claim noises remain exactly standard Gaussian is not guaranteed after selection/averaging.
  Decoding via policy does not prove optimized noise retains its training distribution.
- No expanded32-candidate seed2/3 benchmark,24/48/64 sweep,noise-space MPPI/CEM results,
  action-space CEM,AMP performance comparison,soft sequential score or first-divergence
  outcome evidence found. Missing evidence is not proof teammates never ran them elsewhere.
- Actual TA-feedback text/date was not located. Existing work addresses windows,state timing,
  trajectory scoring,refinement vs sampling and metrics,but do not attribute specific advice
  or causal motivation to TA without the text.

## Consolidated research narrative and remaining gaps

| Comparison | Correct cohort/unit | Result | Interpretation |
|---|---|---|---|
|Height vs error|25 states,5 scenes,2 seeds|finalMSE .004485/.005865/.011437/.011521|descriptive,sparse tall states|
|8s task oracles|400 nested candidates|24/25 tied,no improvement|state/metric selection inadequate|
|Early vs release24s|4 states/cohort|25% vs75% informative|phase and delayed loss matter,confounded|
|Alpha blend|8 states,128 reused candidates|up to4 choices change,no outcome change|no demonstrated benefit|
|Paired continuation|1 endpoint,2 arms|2/2/1 counts both|replanning doesn't fix this metric case|
|Action MPPI|48 reported pairs|delta?.479|implementation underperforms|
|32 vs16 samples|16 reported pairs,seed0|delta+.56|promising limited control|
|Sequential|5 pairs,seed0|delta?.4|changed choices,worse average stacking|

Narrative:separate prediction accuracy from decision quality;explain initially flat task outcomes;
show state timing and longer physical evaluation;then show why count loss is not always collapse.
Present MPPI/sampling as parallel research. End with sequential negative result and unresolved
mechanisms. Most useful immediate evidence task:obtain Jilu's original JSONs and any subsequent
noise/32-candidate results BEFORE repeating runs. Next new small experiments could investigate
sequential first divergence or matched-state policy-vs-perturbed prediction error,not immediate
retraining/full300-scene sweeps. Neither was run here.

Inconsistencies/limits requiring manual verification:
1. MPPI raw episodes,dev seed/configs,verified scene IDs,checkpoint hashes and run logs missing.
2. MPPI runtime seconds vs minutes mismatch;bootstrap is episode-level,not scene-clustered.
3. Candidate14 is another failure;candidate5's hand-contact diagnosis cannot establish ID14's cause.
4. Historical offline reports call paired continuation future work;E07 completed it later.
5. Float32 baseline28.497658 vs offline float64-on-float32 data28.497659 is a precision difference;
   original validation passed;recovered float32 vectors matched exactly. Do not mix silently.
6. Three release transitions right-censored;count gain does not establish persistent stable placement.
7. Artifact mtimes/Git dates are not exact scientific execution dates.
8. No located outcomes for expanded sampling/noise refinement/soft sequential;TA feedback unavailable.
9. Main studies already have committed summaries. Newly recovered LOCAL granular tables/errors/
   trajectories/events are absent from GitHub,not evidence of a newly discovered large completed
   study absent from GitHub. The additional notebook demo is itself committed on Jilu's branch.


## Numerical appendix: E02 scene-weighted summary

| height | states | scenes | candidates | mean_mse | final_mse | rank_correlation | goal_agreement | goal_regret | task_agreement | task_regret |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 5 | 160 | 0.00322492589475587 | 0.0044848675781395285 | 0.8676470588235295 | 0.7 | 0.06835428774356841 | 1.0 | 0.0 |
| 1 | 10 | 5 | 160 | 0.006429747259244323 | 0.005864962143823505 | 0.9611764705882353 | 0.6 | 0.6043638229370117 | 1.0 | 0.0 |
| 2 | 4 | 2 | 64 | 0.010867446311749518 | 0.011436708853580058 | 0.9544117647058823 | 1.0 | 0.0 | 1.0 | 0.0 |
| 3 | 1 | 1 | 16 | 0.017088569700717926 | 0.011521361768245697 | 0.9823529411764707 | 0.0 | 1.4983882904052734 | 1.0 | 0.0 |


## E02 saved uncertainty (scene means, not candidate-level independent samples)

| height | metric | mean | sd | ci95 | scenes |
|---|---|---|---|---|---|
| 0 | mean_mse | 0.00322492589475587 | 0.001431040358643497 | [0.002199859135726001, 0.00440582234878093] | 5 |
| 0 | final_mse | 0.0044848675781395285 | 0.0054541752640209435 | [0.0013441972075088416, 0.009253025153157068] | 5 |
| 0 | goal_agreement | 0.7 | 0.4472135954999579 | [0.3, 1.0] | 5 |
| 0 | task_agreement | 1.0 | 0.0 | [1.0, 1.0] | 5 |
| 0 | goal_regret | 0.06835428774356841 | 0.10611453468600687 | [0.0, 0.16499123871326446] | 5 |
| 0 | task_regret | 0.0 | 0.0 | [0.0, 0.0] | 5 |
| 0 | ranking_correlation | 0.8676470588235295 | 0.09553731675493908 | [0.7876470588235294, 0.9364705882352939] | 5 |
| 1 | mean_mse | 0.006429747259244323 | 0.001900988367851478 | [0.004997687879949808, 0.007925020158290863] | 5 |
| 1 | final_mse | 0.005864962143823505 | 0.0029135921451427086 | [0.0038745960919186473, 0.008334911963320334] | 5 |
| 1 | goal_agreement | 0.6 | 0.22360679774997896 | [0.5, 0.8] | 5 |
| 1 | task_agreement | 1.0 | 0.0 | [1.0, 1.0] | 5 |
| 1 | goal_regret | 0.6043638229370117 | 0.3621144744924133 | [0.29483966827392577, 0.8319633483886719] | 5 |
| 1 | task_regret | 0.0 | 0.0 | [0.0, 0.0] | 5 |
| 1 | ranking_correlation | 0.9611764705882353 | 0.02575839299507216 | [0.9391176470588235, 0.9800000000000001] | 5 |
| 2 | mean_mse | 0.010867446311749518 | 0.006059057777614826 | [0.006583045469596982, 0.015151847153902054] | 2 |
| 2 | final_mse | 0.011436708853580058 | 0.008716498235745685 | [0.005273213842883706, 0.01760020386427641] | 2 |
| 2 | goal_agreement | 1.0 | 0.0 | [1.0, 1.0] | 2 |
| 2 | task_agreement | 1.0 | 0.0 | [1.0, 1.0] | 2 |
| 2 | goal_regret | 0.0 | 0.0 | [0.0, 0.0] | 2 |
| 2 | task_regret | 0.0 | 0.0 | [0.0, 0.0] | 2 |
| 2 | ranking_correlation | 0.9544117647058823 | 0.016637806616154157 | [0.9426470588235293, 0.9661764705882353] | 2 |
| 3 | mean_mse | 0.017088569700717926 | None | None | 1 |
| 3 | final_mse | 0.011521361768245697 | None | None | 1 |
| 3 | goal_agreement | 0.0 | None | None | 1 |
| 3 | task_agreement | 1.0 | None | None | 1 |
| 3 | goal_regret | 1.4983882904052734 | None | None | 1 |
| 3 | task_regret | 0.0 | None | None | 1 |
| 3 | ranking_correlation | 0.9823529411764707 | None | None | 1 |


## E02 future-timestep MSE (offline scene-weighted aggregation)

| height | seconds | states | scenes | mean_mse |
|---|---|---|---|---|
| 0 | 0.5 | 10 | 5 | 0.0021895952872000636 |
| 0 | 1.0 | 10 | 5 | 0.001844968821387738 |
| 0 | 1.5 | 10 | 5 | 0.001742346619721502 |
| 0 | 2.0 | 10 | 5 | 0.001702010864391923 |
| 0 | 2.5 | 10 | 5 | 0.001652444654610008 |
| 0 | 3.0 | 10 | 5 | 0.0020782446954399347 |
| 0 | 3.5 | 10 | 5 | 0.0033088667434640227 |
| 0 | 4.0 | 10 | 5 | 0.0031339228618890045 |
| 0 | 4.5 | 10 | 5 | 0.004493790585547686 |
| 0 | 5.0 | 10 | 5 | 0.0047317610471509395 |
| 0 | 5.5 | 10 | 5 | 0.005137352750170976 |
| 0 | 6.0 | 10 | 5 | 0.00421101744286716 |
| 0 | 6.5 | 10 | 5 | 0.003120289626531303 |
| 0 | 7.0 | 10 | 5 | 0.0033947214600630105 |
| 0 | 7.5 | 10 | 5 | 0.004372611304279417 |
| 0 | 8.0 | 10 | 5 | 0.004484867467544973 |
| 1 | 0.5 | 10 | 5 | 0.002588826569262892 |
| 1 | 1.0 | 10 | 5 | 0.002859332179650664 |
| 1 | 1.5 | 10 | 5 | 0.0042468386818654835 |
| 1 | 2.0 | 10 | 5 | 0.004612716357223689 |
| 1 | 2.5 | 10 | 5 | 0.005816811323165893 |
| 1 | 3.0 | 10 | 5 | 0.006733985454775393 |
| 1 | 3.5 | 10 | 5 | 0.007578132557682693 |
| 1 | 4.0 | 10 | 5 | 0.007293629250489176 |
| 1 | 4.5 | 10 | 5 | 0.007111407094635069 |
| 1 | 5.0 | 10 | 5 | 0.0077906068414449695 |
| 1 | 5.5 | 10 | 5 | 0.007578509533777833 |
| 1 | 6.0 | 10 | 5 | 0.007784193311817944 |
| 1 | 6.5 | 10 | 5 | 0.008147880411706864 |
| 1 | 7.0 | 10 | 5 | 0.008945280499756337 |
| 1 | 7.5 | 10 | 5 | 0.007922843471169472 |
| 1 | 8.0 | 10 | 5 | 0.005864962260238827 |
| 2 | 0.5 | 4 | 2 | 0.0020939925161655992 |
| 2 | 1.0 | 4 | 2 | 0.0031600180082023144 |
| 2 | 1.5 | 4 | 2 | 0.0039036914822645485 |
| 2 | 2.0 | 4 | 2 | 0.005563513259403408 |
| 2 | 2.5 | 4 | 2 | 0.012252515414729714 |
| 2 | 3.0 | 4 | 2 | 0.013672317494638264 |
| 2 | 3.5 | 4 | 2 | 0.013036118005402386 |
| 2 | 4.0 | 4 | 2 | 0.013268402079120278 |
| 2 | 4.5 | 4 | 2 | 0.014009469072334468 |
| 2 | 5.0 | 4 | 2 | 0.014173813397064805 |
| 2 | 5.5 | 4 | 2 | 0.013241984881460667 |
| 2 | 6.0 | 4 | 2 | 0.014570513856597245 |
| 2 | 6.5 | 4 | 2 | 0.013713079213630408 |
| 2 | 7.0 | 4 | 2 | 0.012858728412538767 |
| 2 | 7.5 | 4 | 2 | 0.012924271519295871 |
| 2 | 8.0 | 4 | 2 | 0.011436708620749414 |
| 3 | 0.5 | 1 | 1 | 0.004809137433767319 |
| 3 | 1.0 | 1 | 1 | 0.022766081616282463 |
| 3 | 1.5 | 1 | 1 | 0.02212258242070675 |
| 3 | 2.0 | 1 | 1 | 0.01550321839749813 |
| 3 | 2.5 | 1 | 1 | 0.018199672922492027 |
| 3 | 3.0 | 1 | 1 | 0.01890009082853794 |
| 3 | 3.5 | 1 | 1 | 0.019590694457292557 |
| 3 | 4.0 | 1 | 1 | 0.020826002582907677 |
| 3 | 4.5 | 1 | 1 | 0.01898960955440998 |
| 3 | 5.0 | 1 | 1 | 0.016980143263936043 |
| 3 | 5.5 | 1 | 1 | 0.016368577256798744 |
| 3 | 6.0 | 1 | 1 | 0.01594574563205242 |
| 3 | 6.5 | 1 | 1 | 0.018330655992031097 |
| 3 | 7.0 | 1 | 1 | 0.019574083387851715 |
| 3 | 7.5 | 1 | 1 | 0.012989441864192486 |
| 3 | 8.0 | 1 | 1 | 0.011521362699568272 |


## E02 exact state census and rankings

| id | scene | sample_seed | initial_count | goal_index | model_index | goal_oracle_index | ranking_correlation | goal_regret | task_regret |
|---|---|---|---|---|---|---|---|---|---|
| s100035-r0-t00010 | 100035 | 0 | 0 | 0 | 0 | 0 | 0.9264705882352942 | 0.0 | 0 |
| s100035-r0-t00250 | 100035 | 0 | 1 | 3 | 11 | 14 | 0.9529411764705882 | 1.410482406616211 | 0 |
| s100035-r0-t00625 | 100035 | 0 | 2 | 7 | 14 | 14 | 0.9529411764705882 | 0.0 | 0 |
| s100035-r2-t00010 | 100035 | 2 | 0 | 0 | 1 | 1 | 0.9382352941176471 | 0.0 | 0 |
| s100035-r2-t00255 | 100035 | 2 | 1 | 3 | 8 | 8 | 0.9264705882352942 | 0.0 | 0 |
| s100035-r2-t00740 | 100035 | 2 | 2 | 7 | 11 | 11 | 0.9794117647058824 | 0.0 | 0 |
| s100035-r2-t01110 | 100035 | 2 | 3 | 12 | 11 | 5 | 0.9823529411764707 | 1.4983882904052734 | 0 |
| s100038-r0-t00010 | 100038 | 0 | 0 | 0 | 9 | 3 | 0.5970588235294118 | 0.3433877229690552 | 0 |
| s100038-r0-t00325 | 100038 | 0 | 1 | 3 | 9 | 9 | 1.0 | 0.0 | 0 |
| s100038-r0-t00645 | 100038 | 0 | 2 | 7 | 3 | 3 | 0.8970588235294116 | 0.0 | 0 |
| s100038-r2-t00010 | 100038 | 2 | 0 | 0 | 12 | 11 | 0.8764705882352942 | 0.13979703187942505 | 0 |
| s100038-r2-t00305 | 100038 | 2 | 1 | 3 | 2 | 8 | 0.961764705882353 | 1.1882867813110352 | 0 |
| s100038-r2-t00695 | 100038 | 2 | 2 | 7 | 13 | 13 | 0.988235294117647 | 0.0 | 0 |
| s100057-r0-t00010 | 100057 | 0 | 0 | 0 | 4 | 4 | 0.8617647058823529 | 0.0 | 0 |
| s100057-r0-t00255 | 100057 | 0 | 1 | 2 | 8 | 3 | 0.9852941176470588 | 1.9069547653198242 | 0 |
| s100057-r2-t00010 | 100057 | 2 | 0 | 0 | 12 | 9 | 0.7264705882352941 | 0.20035812258720398 | 0 |
| s100057-r2-t00325 | 100057 | 2 | 1 | 3 | 2 | 2 | 0.9588235294117649 | 0.0 | 0 |
| s100060-r0-t00010 | 100060 | 0 | 0 | 0 | 15 | 15 | 0.8941176470588235 | 0.0 | 0 |
| s100060-r0-t00350 | 100060 | 0 | 1 | 4 | 11 | 11 | 0.9794117647058824 | 0.0 | 0 |
| s100060-r2-t00010 | 100060 | 2 | 0 | 0 | 4 | 4 | 0.9735294117647059 | 0.0 | 0 |
| s100060-r2-t00385 | 100060 | 2 | 1 | 4 | 11 | 11 | 0.9911764705882352 | 0.0 | 0 |
| s100069-r0-t00010 | 100069 | 0 | 0 | 0 | 11 | 11 | 0.9088235294117648 | 0.0 | 0 |
| s100069-r0-t00260 | 100069 | 0 | 1 | 3 | 3 | 3 | 0.9411764705882352 | 0.0 | 0 |
| s100069-r2-t00010 | 100069 | 2 | 0 | 0 | 0 | 0 | 0.9735294117647059 | 0.0 | 0 |
| s100069-r2-t00240 | 100069 | 2 | 1 | 3 | 6 | 12 | 0.9147058823529413 | 1.5379142761230469 | 0 |


## E04 selection and censoring

| scene | sample_seed | target_step | initial_count | lead_seconds | placement_phase | observed_post_transition_steps | transition_right_censored |
|---|---|---|---|---|---|---|---|
| 100035 | 0 | 610 | 1 | 1.1 | placing | 5 | False |
| 100035 | 2 | 1100 | 2 | 1.0 | touch | 1 | True |
| 100038 | 0 | 630 | 1 | 1.4 | placing | 2 | True |
| 100038 | 2 | 680 | 1 | 1.2 | touch | 4 | True |


## E03/E04 cohort and window statistics

| cohort | seconds | states | informative_states | mean_distinct_outcomes | improving_fraction | decreasing_fraction | oracle_agreement | informative_oracle_agreement | mean_regret | initial_member_loss_fraction | changed_pair_fraction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| early | 8.0 | 4 | 1 | 1.25 | 0.0 | 0.015625 | 1.0 | 1.0 | 0.0 | 0.015625 | 0.0 |
| early | 16.0 | 4 | 1 | 1.25 | 0.0 | 0.015625 | 1.0 | 1.0 | 0.0 | 0.015625 | 0.0 |
| early | 24.0 | 4 | 1 | 1.25 | 0.0 | 0.015625 | 1.0 | 1.0 | 0.0 | 0.015625 | 0.0 |
| pre_release | 8.0 | 4 | 1 | 1.5 | 0.953125 | 0.015625 | 1.0 | 1.0 | 0.0 | 0.015625 | 0.0 |
| pre_release | 16.0 | 4 | 2 | 1.75 | 0.9375 | 0.03125 | 1.0 | 1.0 | 0.0 | 0.03125 | 0.035416666666666666 |
| pre_release | 24.0 | 4 | 3 | 2.5 | 0.90625 | 0.046875 | 0.75 | 0.6666666666666666 | 0.25 | 0.0625 | 0.09375 |


## E03/E04 eight-second model and selection statistics

| cohort | seconds | goal_agreement_8s | mean_final_prediction_mse_8s | mean_prediction_mse_8s | mean_goal_regret_8s | mean_goal_ranking_correlation_8s | selected_advantage_over_candidate_mean |
|---|---|---|---|---|---|---|---|
| early | 8.0 | 0.25 | 0.00921405473491177 | 0.010140275000594556 | 1.2039563655853271 | 0.9544117647058823 | 0.015625 |
| early | 16.0 | 0.25 | 0.00921405473491177 | 0.010140275000594556 | 1.2039563655853271 | 0.9544117647058823 | 0.03125 |
| early | 24.0 | 0.25 | 0.00921405473491177 | 0.010140275000594556 | 1.2039563655853271 | 0.9544117647058823 | 0.03125 |
| pre_release | 8.0 | 0.5 | 0.01918795029632747 | 0.015552705619484186 | 2.4178199768066406 | 0.9433823529411764 | 0.078125 |
| pre_release | 16.0 | 0.5 | 0.01918795029632747 | 0.015552705619484186 | 2.4178199768066406 | 0.9433823529411764 | 0.125 |
| pre_release | 24.0 | 0.5 | 0.01918795029632747 | 0.015552705619484186 | 2.4178199768066406 | 0.9433823529411764 | -0.09375 |


## E03/E04 per-state outcomes and rank changes

| cohort | id | initial_count | seconds | distinct_outcomes | selected_index | selected_count | oracle_count | regret | vs_8s_newly_distinguished_pair_fraction | vs_8s_strict_reversal_fraction |
|---|---|---|---|---|---|---|---|---|---|---|
| early | s100035-r0-t00250 | 1 | 8.0 | 1 | 11 | 1 | 1 | 0 | 0.0 |  |
| early | s100035-r0-t00250 | 1 | 16.0 | 1 | 11 | 1 | 1 | 0 | 0.0 |  |
| early | s100035-r0-t00250 | 1 | 24.0 | 1 | 11 | 1 | 1 | 0 | 0.0 |  |
| early | s100035-r2-t01110 | 3 | 8.0 | 2 | 11 | 3 | 3 | 0 | 0.0 | 0.0 |
| early | s100035-r2-t01110 | 3 | 16.0 | 2 | 11 | 3 | 3 | 0 | 0.0 | 0.0 |
| early | s100035-r2-t01110 | 3 | 24.0 | 2 | 11 | 3 | 3 | 0 | 0.0 | 0.0 |
| early | s100038-r0-t00645 | 2 | 8.0 | 1 | 3 | 2 | 2 | 0 | 0.0 |  |
| early | s100038-r0-t00645 | 2 | 16.0 | 1 | 3 | 2 | 2 | 0 | 0.0 |  |
| early | s100038-r0-t00645 | 2 | 24.0 | 1 | 3 | 2 | 2 | 0 | 0.0 |  |
| early | s100057-r0-t00255 | 1 | 8.0 | 1 | 8 | 1 | 1 | 0 | 0.0 |  |
| early | s100057-r0-t00255 | 1 | 16.0 | 1 | 8 | 1 | 1 | 0 | 0.0 |  |
| early | s100057-r0-t00255 | 1 | 24.0 | 1 | 8 | 1 | 1 | 0 | 0.0 |  |
| pre_release | s100035-r0-t00610-timing | 1 | 8.0 | 1 | 12 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100035-r0-t00610-timing | 1 | 16.0 | 1 | 12 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100035-r0-t00610-timing | 1 | 24.0 | 1 | 12 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100035-r2-t01100-timing | 2 | 8.0 | 3 | 9 | 3 | 3 | 0 | 0.0 | 0.0 |
| pre_release | s100035-r2-t01100-timing | 2 | 16.0 | 3 | 9 | 3 | 3 | 0 | 0.008333333333333333 | 0.0 |
| pre_release | s100035-r2-t01100-timing | 2 | 24.0 | 4 | 9 | 3 | 3 | 0 | 0.008333333333333333 | 0.0 |
| pre_release | s100038-r0-t00630-timing | 1 | 8.0 | 1 | 5 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100038-r0-t00630-timing | 1 | 16.0 | 2 | 5 | 2 | 2 | 0 | 0.125 |  |
| pre_release | s100038-r0-t00630-timing | 1 | 24.0 | 3 | 5 | 1 | 2 | 1 | 0.24166666666666667 |  |
| pre_release | s100038-r2-t00680-timing | 1 | 8.0 | 1 | 5 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100038-r2-t00680-timing | 1 | 16.0 | 1 | 5 | 2 | 2 | 0 | 0.0 |  |
| pre_release | s100038-r2-t00680-timing | 1 | 24.0 | 2 | 5 | 2 | 2 | 0 | 0.125 |  |


## E05 all alpha/window results

| alpha | seconds | states | informative_states | changed_selections | improved | worsened | tied | mean_regret |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 8 | 8 | 2 | 4 | 0 | 0 | 8 | 0.0 |
| 0.0 | 16 | 8 | 3 | 4 | 0 | 0 | 8 | 0.0 |
| 0.0 | 24 | 8 | 4 | 4 | 0 | 0 | 8 | 0.125 |
| 0.25 | 8 | 8 | 2 | 3 | 0 | 0 | 8 | 0.0 |
| 0.25 | 16 | 8 | 3 | 3 | 0 | 0 | 8 | 0.0 |
| 0.25 | 24 | 8 | 4 | 3 | 0 | 0 | 8 | 0.125 |
| 0.5 | 8 | 8 | 2 | 1 | 0 | 0 | 8 | 0.0 |
| 0.5 | 16 | 8 | 3 | 1 | 0 | 0 | 8 | 0.0 |
| 0.5 | 24 | 8 | 4 | 1 | 0 | 0 | 8 | 0.125 |
| 0.75 | 8 | 8 | 2 | 0 | 0 | 0 | 8 | 0.0 |
| 0.75 | 16 | 8 | 3 | 0 | 0 | 0 | 8 | 0.0 |
| 0.75 | 24 | 8 | 4 | 0 | 0 | 0 | 8 | 0.125 |
| 1.0 | 8 | 8 | 2 | 0 | 0 | 0 | 8 | 0.0 |
| 1.0 | 16 | 8 | 3 | 0 | 0 | 0 | 8 | 0.0 |
| 1.0 | 24 | 8 | 4 | 0 | 0 | 0 | 8 | 0.125 |


## E06 candidate5 vs14 vs retaining example13

| candidate | retains_two_at_24s | mean_mse | final_mse | predicted_terminal | actual_terminal | predicted_mean | actual_mean | final_count | count_8s | initial_retained_8s | height_m_8s | count_16s | initial_retained_16s | height_m_16s | count_24s | initial_retained_24s | height_m_24s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | False | 0.01901481959859715 | 0.029998798312002844 | 28.497659062268212 | 41.730911862923676 | 24.40677882585743 | 29.53641093822833 | 1 | 2 | 1 | 0.10998255521682439 | 2 | 1 | 0.10998255645848519 | 1 | 1 | 0.054764533415446764 |
| 14 | False | 0.026710185813089517 | 0.015883425485166452 | 39.87810412733597 | 45.57947433926165 | 35.45798281192242 | 43.07764236620574 | 0 | 2 | 1 | 0.10998361463311684 | 1 | 1 | 0.05458644653185378 | 0 | 0 | 0.0 |
| 13 | True | 0.02077570164003719 | 0.023588773452293783 | 59.69427388114855 | 70.17027773610971 | 41.28628897130534 | 46.38069019545901 | 2 | 2 | 1 | 0.10998464497534088 | 2 | 1 | 0.10998464617215457 | 2 | 1 | 0.1099846473684776 |


## E06 count-transition events (0.1-second resolution)

| candidate | seconds | previous_count | count | height_m | initial_members_retained |
|---|---|---|---|---|---|
| 5 | 1.4 | 1 | 2 | 0.10999195823958144 | 1 |
| 5 | 21.3 | 2 | 1 | 0.05561644804032754 | 1 |
| 14 | 1.2 | 1 | 2 | 0.10998341795086637 | 1 |
| 14 | 13.2 | 2 | 1 | 0.05511181791065259 | 1 |
| 14 | 17.6 | 1 | 0 | 0.0 | 0 |
| 14 | 17.7 | 0 | 1 | 0.05463117267016339 | 1 |
| 14 | 17.9 | 1 | 0 | 0.0 | 0 |
| 13 | 1.3 | 1 | 2 | 0.10998463918352155 | 1 |


## E07 physical-event evidence

| arm | loss_seconds | upper_hand_contacts_at_loss | support_at_loss | upper_z_before_loss | upper_z_at_loss | upper_z_end | support_break_seconds | upper_ground_contact_any |
|---|---|---|---|---|---|---|---|---|
| policy_replay | 21.3 | 4 | True | 0.08246836096601852 | 0.08278587927104558 | 0.08175955820305046 | [] | False |
| world_model_planner | 22.4 | 2 | True | 0.08246836081041908 | 0.08246028752006988 | 0.0993412040175431 | [23.2, 23.3, 23.4, 23.5, 23.6, 23.7, 23.8, 23.9, 24.0] | False |


## E08?E10 reported aggregate results (original precision)

| cohort | method | scenes | policy_seeds | episodes | mean_peak | ge1 | ge2 | ge3 | ge4 | grasp | planning_s_per_episode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| held-out | baseline16 | 16 | 0,2,3 | 48 | 1.417 | 0.875 | 0.396 | 0.125 | 0.021 | 0.979 | 207 |
| held-out | action_mppi | 16 | 0,2,3 | 48 | 0.938 | 0.729 | 0.188 | 0.021 | 0 | 0.938 | 356 |
| seed0-control | baseline16 | 16 | 0 | 16 | 1.062 |  |  |  |  |  |  |
| seed0-control | baseline32 | 16 | 0 | 16 | 1.625 |  |  |  |  |  |  |
| seed0-control | action_mppi | 16 | 0 | 16 | 0.875 |  |  |  |  |  |  |


## E09/E10 reported paired comparisons

| comparison | paired_episodes | scenes | mean_difference | ci_low | ci_high | wins | ties | losses | time_ratio |
|---|---|---|---|---|---|---|---|---|---|
| MPPI minus baseline16; seeds 0,2,3 | 48 | 16 | -0.479 | -0.812 | -0.146 | 11 | 12 | 25 | 1.72 |
| MPPI minus baseline16; seed0 | 16 | 16 | -0.19 | -0.69 | 0.31 | 5 | 5 | 6 | 1.71 |
| baseline32 minus baseline16; seed0 | 16 | 16 | 0.56 | 0.13 | 1.0 | 10 | 3 | 3 | 1.75 |


## MPPI scene-ID reconstruction limitation

Applying the inspected split function to the report?s start100086 gives EXPECTED IDs:

100087, 100098, 100102, 100137, 100145, 100152, 100164, 100166, 100169, 100175, 100183, 100186, 100187, 100195, 100219, 100221.

These are reconstructed protocol IDs, not verified episode metadata. Exact dev IDs and seed unavailable. Confirm with original run JSONs before presenting as recorded IDs.


## E11 episode-level progression and physical metrics

| method | scene_seed | policy_seed | steps | max_placed | final_count | goal_index | goals | grasp_steps | lifted_steps | stage_steps | selection_changes | selection_count | arrival_batches | agent_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sequential | 100035 | 0 | 1795 | 2 | 2 | 7 | 18 | 411 | 349 | [245, 651] | 75 | 359 | 102 | 26.6 |
| sequential | 100038 | 0 | 1795 | 0 | 0 | 2 | 19 | 201 | 37 | [] | 61 | 359 | 82 | 25.9 |
| sequential | 100057 | 0 | 1795 | 0 | 0 | 2 | 18 | 96 | 0 | [] | 18 | 359 | 24 | 25.5 |
| sequential | 100060 | 0 | 1795 | 0 | 0 | 1 | 19 | 174 | 36 | [] | 15 | 359 | 20 | 25.1 |
| sequential | 100069 | 0 | 1795 | 3 | 3 | 16 | 19 | 732 | 577 | [272, 558, 966] | 172 | 359 | 231 | 26.0 |
| goal | 100035 | 0 | 1795 | 2 | 2 | 10 | 18 | 424 | 340 | [247, 621] |  |  |  | 26.4 |
| goal | 100038 | 0 | 1795 | 2 | 2 | 11 | 19 | 566 | 349 | [323, 642] |  |  |  | 25.8 |
| goal | 100057 | 0 | 1795 | 1 | 1 | 2 | 18 | 184 | 142 | [252] |  |  |  | 25.8 |
| goal | 100060 | 0 | 1795 | 1 | 1 | 7 | 19 | 304 | 199 | [346] |  |  |  | 26.0 |
| goal | 100069 | 0 | 1795 | 1 | 1 | 11 | 19 | 661 | 436 | [258] |  |  |  | 25.8 |


## Figure catalog and captions

All new charts are offline summaries; original-source charts and frames retain source provenance.


### Figure 1: pilot-prediction-by-height.png

!Per-state boxplots, not a causal height effect; tall groups have only4 and1 states (`results/planner_experiments/archive/presentation_evidence/figures/pilot-prediction-by-height.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-prediction-by-height.png`. Study: E02 pretrained diagnostics. Sample: 25 per-state means; group sizes10,10,4,1. Axes/units: x=initial connected count0?3; y=terminal latent MSE; boxplots across states. Interpretation: Per-state boxplots, not a causal height effect; tall groups have only4 and1 states.


### Figure 2: pilot-prediction-by-horizon.png

!Error varies across prediction time and sampled stack height; not all curves increase monotonically (`results/planner_experiments/archive/presentation_evidence/figures/pilot-prediction-by-horizon.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-prediction-by-horizon.png`. Study: E02 pretrained diagnostics. Sample: 25 states,5 scenes,policy seeds0/2; scene-weighted curves by height. Axes/units: x=future block1?16 (0.5s each); y=scene-weighted latent MSE. Interpretation: Error varies across prediction time and sampled stack height; not all curves increase monotonically.


### Figure 3: pilot-candidate-ranking.png

!Representative rank scatter, not all400 candidates; high correlation does not prove task usefulness (`results/planner_experiments/archive/presentation_evidence/figures/pilot-candidate-ranking.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-candidate-ranking.png`. Study: E02 pretrained diagnostics. Sample: 4 representative states,16 candidates each; selected from25 states by median finalMSE within height. Axes/units: x=predicted rank0?15; y=actual8s goal-distance rank0?15; diagonal=agreement. Interpretation: Representative rank scatter, not all400 candidates; high correlation does not prove task usefulness.


### Figure 4: pilot-oracle-agreement.png

!Task agreement is inflated by24/25 all-tied candidate sets (`results/planner_experiments/archive/presentation_evidence/figures/pilot-oracle-agreement.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-oracle-agreement.png`. Study: E02 pretrained diagnostics. Sample: 25 states,5 scenes; equal scene weighting within height. Axes/units: x=initial count; y=tie-aware oracle agreement fraction0?1. Interpretation: Task agreement is inflated by24/25 all-tied candidate sets.


### Figure 5: pilot-oracle-regret.png

!Zero task regret reflects coarse tied outcomes; one-scene height3 has no uncertainty interval (`results/planner_experiments/archive/presentation_evidence/figures/pilot-oracle-regret.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-oracle-regret.png`. Study: E02 pretrained diagnostics. Sample: 25 states,5 scenes; scene-weighted means and1000-bootstrap95% intervals where available. Axes/units: x=initial count; y=goal regret(squared latent L2) or task regret(boxes). Interpretation: Zero task regret reflects coarse tied outcomes; one-scene height3 has no uncertainty interval.


### Figure 6: pilot-candidate-quality.png

!No8s candidate improvement in the earliest-state pilot; not general policy incapacity (`results/planner_experiments/archive/presentation_evidence/figures/pilot-candidate-quality.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/pilot/plots/h16-candidate-quality.png`. Study: E02 pretrained diagnostics. Sample: 25 states x16 candidates;per-state improvement fractions. Axes/units: x=initial count; y=fraction ending above initial count. Interpretation: No8s candidate improvement in the earliest-state pilot; not general policy incapacity.


### Figure 7: early-vs-release-informativeness.png

!State timing and window length both affect discrimination (`results/planner_experiments/archive/presentation_evidence/figures/early-vs-release-informativeness.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/state_timing/plots/cohort-informativeness.png`. Study: E03/E04. Sample: 4 states and 64 candidates per cohort. Axes/units: evaluation seconds; fraction informative. Interpretation: State timing and window length both affect discrimination.


### Figure 8: release-state-outcomes-regret.png

!Selected candidate develops regret at 24 seconds (`results/planner_experiments/archive/presentation_evidence/figures/release-state-outcomes-regret.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/state_timing/evaluation/plots/state-outcomes-and-regret.png`. Study: E04. Sample: 4 states x 16 candidates, reused at 3 windows. Axes/units: seconds; connected count / regret in boxes. Interpretation: Selected candidate develops regret at 24 seconds.


### Figure 9: trajectory-alpha-regret.png

!Changed selection does not improve task outcomes (`results/planner_experiments/archive/presentation_evidence/figures/trajectory-alpha-regret.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/trajectory_scoring/regret-by-alpha.png`. Study: E05. Sample: 8 states x 16 candidates, 5 alpha values. Axes/units: alpha; mean task regret in boxes. Interpretation: Changed selection does not improve task outcomes.


### Figure 10: candidate5-latent-error-goal-trajectories.png

!Candidate 5 is actual eight-second goal oracle despite later count loss (`results/planner_experiments/archive/presentation_evidence/figures/candidate5-latent-error-goal-trajectories.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/failure_timeline/latent-goal-trajectories.png`. Study: E06. Sample: 16 candidates, 16 latent timesteps. Axes/units: seconds 0.5?8; latent MSE and squared-L2 goal distance. Interpretation: Candidate 5 is actual eight-second goal oracle despite later count loss.


### Figure 11: candidate5-retention-action-timeline.png

!Count loss is not by itself evidence of falling (`results/planner_experiments/archive/presentation_evidence/figures/candidate5-retention-action-timeline.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/failure_timeline/failure-timeline.png`. Study: E06. Sample: 16 candidates; one saved state. Axes/units: seconds 0?24; boxes, counted height m, normalized command RMS. Interpretation: Count loss is not by itself evidence of falling.


### Figure 12: paired-continuation-contact-motion.png

!Policy count loss is hand-contact exclusion, not a fall (`results/planner_experiments/archive/presentation_evidence/figures/paired-continuation-contact-motion.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/paired_continuation/paired-outcomes.png`. Study: E07. Sample: one state, one candidate, two continuation arms. Axes/units: seconds; count, hand contacts, upper center z m. Interpretation: Policy count loss is hand-contact exclusion, not a fall.


### Figure 13: candidate5-vs14-count-height.png

!Candidate 13 is a retaining example; both 5 and 14 lose counted members. Dashed line starts policy-only continuation. (`results/planner_experiments/archive/presentation_evidence/figures/candidate5-vs14-count-height.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/results/state_timing/evaluation/traces/s100038-r0-t00630-timing.npz`. Study: E06. Sample: one state; 3 of 16 candidates. Axes/units: seconds; connected count; counted height m. Interpretation: Candidate 13 is a retaining example; both 5 and 14 lose counted members. Dashed line starts policy-only continuation..


### Figure 14: sequential-peak-boxes-by-scene.png

!One gain, three losses, one tie; not a significance claim (`results/planner_experiments/archive/presentation_evidence/figures/sequential-peak-boxes-by-scene.png`, in `results_archive.tar.gz`)

Source: `results/sequential_subgoals_v1/paired.csv`. Study: E11. Sample: 5 paired episodes, 5 scenes, seed 0. Axes/units: scene ID; peak boxes. Interpretation: One gain, three losses, one tie; not a significance claim.


### Figure 15: mppi-and-candidate-budget-comparisons.png

!Report-only aggregates; do not compare across different seed cohorts (`results/planner_experiments/archive/presentation_evidence/figures/mppi-and-candidate-budget-comparisons.png`, in `results_archive.tar.gz`)

Source: `origin/jilu/planner-tuning:docs/experiments/mppi_report.md`. Study: E09/E10. Sample: 48 paired episodes left; 16 paired episodes right. Axes/units: method; mean peak boxes. Interpretation: Report-only aggregates; do not compare across different seed cohorts.


### Figure 16: saved-state-release-context.png

!Images illustrate state timing, not continuation or candidate14 physical causation (`results/planner_experiments/archive/presentation_evidence/figures/saved-state-release-context.png`, in `results_archive.tar.gz`)

Source: `state_timing/collected/states/s100038-r0-t00630-timing.npz; pilot/states/s100038-r0-t00645.npz`. Study: E04/E06. Sample: one scene/seed, two original observations. Axes/units: front/side RGB images; control step. Interpretation: Images illustrate state timing, not continuation or candidate14 physical causation.


### Figure 17: notebook-scripted-goal-frames.png

!Scripted goal frames, NOT observed planner success frames (`results/planner_experiments/archive/presentation_evidence/figures/notebook-scripted-goal-frames.png`, in `results_archive.tar.gz`)

Source: `origin/jilu/planner-tuning:assignment/planning/colab.ipynb`. Study: E01. Sample: one scene 100038, eight displayed scripted goals. Axes/units: reference images; labeled control steps. Interpretation: Scripted goal frames, NOT observed planner success frames.


### Figure 18: notebook-policy-only-rollout-frames.png

!Observed notebook rollout; planner video bottom half is target, not a second observed rollout (`results/planner_experiments/archive/presentation_evidence/figures/notebook-policy-only-rollout-frames.png`, in `results_archive.tar.gz`)

Source: `origin/jilu/planner-tuning:assignment/planning/colab.ipynb embedded video`. Study: E01. Sample: one scene 100038, one seed; three frames. Axes/units: video frame index; RGB. Interpretation: Observed notebook rollout; planner video bottom half is target, not a second observed rollout.


### Figure 19: notebook-baseline-planner-rollout-frames.png

!Observed notebook rollout; planner video bottom half is target, not a second observed rollout (`results/planner_experiments/archive/presentation_evidence/figures/notebook-baseline-planner-rollout-frames.png`, in `results_archive.tar.gz`)

Source: `origin/jilu/planner-tuning:assignment/planning/colab.ipynb embedded video`. Study: E01. Sample: one scene 100038, one seed; three frames. Axes/units: video frame index; RGB. Interpretation: Observed notebook rollout; planner video bottom half is target, not a second observed rollout.


### Figure 20: objective-baseline-score.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-baseline-score.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/baseline-score.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 21: objective-sequential-progress.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-sequential-progress.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/sequential-progress.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 22: objective-sequential-ranking.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-sequential-ranking.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/sequential-ranking.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 23: objective-proposed-normalized-score.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-proposed-normalized-score.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/proposed-normalized-score.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 24: objective-goal-distances.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-goal-distances.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/goal-distances.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 25: objective-observed-goal-progression.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-observed-goal-progression.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/observed-goal-progression.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 26: objective-proposed-soft-score.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-proposed-soft-score.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/proposed-soft-score.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


### Figure 27: objective-predicted-arrival.png

!Proposed soft scores are untested; filename identifies them (`results/planner_experiments/archive/presentation_evidence/figures/objective-predicted-arrival.png`, in `results_archive.tar.gz`)

Source: `assignment/training/planning/sarah/experiments/docs/equations/predicted-arrival.png`. Study: E11 / proposals. Sample: mathematical definition, no samples. Axes/units: symbolic, no axes. Interpretation: Proposed soft scores are untested; filename identifies them.


## Key-data dictionary

| file | rows | columns |
|---|---|---|
| alpha_selections.csv | 120 | state, cohort, alpha, seconds, baseline_candidate, selected_candidate, score, score_ties, selection_changed, terminal_distance, mean_trajectory_distance, actual_count, baseline_count, task_regret, baseline_regret, task_delta, comparison, distinct_outcomes, informative, initial_members_retained, retains_initial_count, retains_8s_count |
| alpha_summary.csv | 15 | alpha, seconds, states, informative_states, changed_selections, improved, worsened, tied, mean_regret |
| candidate5_14_13_comparison.csv | 3 | candidate, retains_two_at_24s, mean_mse, final_mse, predicted_terminal, actual_terminal, predicted_mean, actual_mean, final_count, count_8s, initial_retained_8s, height_m_8s, count_16s, initial_retained_16s, height_m_16s, count_24s, initial_retained_24s, height_m_24s |
| experiment_inventory.csv | 11 | id, study, date_evidence, sample, evidence_source |
| failure_action_windows.csv | 5 | start, end, candidate5_action_rms, good_action_rms_min, good_action_rms_max, candidate5_action_change, good_change_min, good_change_max, candidate5_height_min, candidate5_height_max |
| failure_candidate_summary.csv | 16 | candidate, retains_two_at_24s, mean_mse, final_mse, predicted_terminal, actual_terminal, predicted_mean, actual_mean, final_count |
| failure_count_events.csv | 8 | candidate, seconds, previous_count, count, height_m, initial_members_retained |
| failure_latent_curves.csv | 256 | candidate, seconds, mse, predicted_goal_distance, actual_goal_distance |
| figure_catalog.csv | 27 | file, source, experiment, sample, axes_units, interpretation |
| mppi_reported_aggregates.csv | 5 | cohort, method, scenes, policy_seeds, episodes, mean_peak, ge1, ge2, ge3, ge4, grasp, planning_s_per_episode |
| mppi_reported_paired_comparisons.csv | 3 | comparison, paired_episodes, scenes, mean_difference, ci_low, ci_high, wins, ties, losses, time_ratio |
| paired_continuation_timeline.csv | 322 | arm, seconds, count, upper_hand_contacts, upper_supported_by_base, upper_z, initial_members_retained |
| pilot_candidates.csv | 400 | candidate, predicted_goal_distance, actual_goal_distance, predicted_rank, actual_rank, final_mse, mean_mse, mse_by_step, final_count, maximum_count, minimum_count, count_loss, final_height_m, maximum_height_m, improves, state_id, scene, initial_count, final_initial_members_retained, minimum_initial_members_retained |
| pilot_height_statistics.csv | 60 | height, states, candidates, metric, mean, sd, ci95, scenes |
| pilot_mse_by_time.csv | 64 | height, seconds, states, scenes, mean_mse |
| pilot_source_episodes.csv | 10 | episode, scene, sample_seed, state_ids, counts, control_steps |
| pilot_states.csv | 25 | initial_count, horizon_blocks, candidates, model_index, goal_oracle_index, task_oracle_index, model_ties, model_goal_oracle_overlap, model_task_oracle_overlap, goal_oracle_ties, task_oracle_ties, goal_agreement, task_agreement, goal_oracles_share_task_best, goal_selected_task_count, selected_goal_distance, oracle_goal_distance, goal_regret, selected_task_count, oracle_task_count, task_regret, improving_count, improving_fraction, any_improvement, final_mse, mean_mse, ranking_correlation, mse_by_step, id, scene, sample_seed, step, goal_index |
| prediction_recovery_checks.csv | 8 | state, terminal_max_abs_error, baseline_index |
| protocol_records.csv | 19 | source, field, value |
| runtime_records.csv | 9 | source, elapsed_seconds, exit_code, workers, complete, states, candidate_trajectories |
| sequential_episodes.csv | 10 | kind, policy_seed, scene_seed, success, steps, max_placed, goal_index, goals, selection_count, selection_changes, arrival_batches, final_count, first_placement_step, ground_falls, grasp_steps, lifted_steps, stage_steps, agent_s, seconds |
| sequential_paired.csv | 5 | scene_seed, baseline_peak, sequential_peak, difference, baseline_steps, sequential_steps, baseline_agent_s, sequential_agent_s, changed, decisions |
| source_provenance.csv | 88 | source, sha256, bytes, mtime_utc |
| window_candidates.csv | 384 | seconds, candidate, initial_count, final_count, maximum_count, minimum_count, improves, decreases, count_loss, first_improvement_seconds, final_height_m, maximum_height_m, initial_members_retained, selected, id, scene, source_candidate, predicted_goal_distance_8s, actual_goal_distance_8s, prediction_mse_8s, cohort, placement_phase |
| window_cohort_summary.csv | 6 | seconds, states, informative_states, informative_fraction, mean_distinct_outcomes, improving_fraction, decreasing_fraction, oracle_agreement, informative_oracle_agreement, mean_regret, changed_pair_fraction, cohort, improving_states, failure_only_states, initial_member_loss_fraction, goal_agreement_8s, mean_final_prediction_mse_8s, mean_prediction_mse_8s, mean_goal_regret_8s, mean_goal_ranking_correlation_8s, selected_advantage_over_candidate_mean |
| window_states.csv | 24 | seconds, initial_count, distinct_outcomes, informative, selected_index, oracle_index, oracle_ties, oracle_agreement, oracle_agreement_informative, selected_count, oracle_count, regret, improving_fraction, decreasing_fraction, transient_loss_fraction, mean_final_count, mean_maximum_count, predicted_task_rank_correlation, vs_8s_pair_relation_changed_fraction, vs_8s_newly_distinguished_pair_fraction, vs_8s_strict_reversal_fraction, vs_8s_rank_correlation, vs_previous_pair_relation_changed_fraction, vs_previous_newly_distinguished_pair_fraction, vs_previous_strict_reversal_fraction, vs_previous_rank_correlation, id, scene, sample_seed, step, mean_prediction_mse_8s, final_prediction_mse_8s, goal_oracle_agreement_8s, goal_oracle_regret_8s, cumulative_candidate_runtime_seconds, cohort, placement_phase, lead_seconds, goal_ranking_correlation_8s, has_improving_candidate, failure_only_differences, initial_member_loss_fraction, selected_advantage_over_candidate_mean |


CSV blank fields mean unavailable/not applicable, not zero. Fractions are0?1 unless labeled
percent. Lists (ties,stage steps,MSE curves) are serialized. Candidate rows are nested observations.
The source_provenance.csv hashes exact input files/Git objects; this package does not contain secrets,
environment variables,checkpoints or full simulation archives. protocol_records.csv contains only
selected scientific configuration/command fields. Source artifacts were read, not modified.
