"""What the final evaluation runs: the official protocol, artifacts and agent configurations.

Every configuration is passed unchanged to the official evaluator
(`python -m assignment.training.planning.evaluate`) as `--kind` plus one `--configs` JSON
object. Nothing here changes scenes, seeds, horizon, target count, metric or success rule.
"""
from dataclasses import dataclass
import json

# Stage 5 protocol (assignment/training/README.md). These four are passed explicitly.
OFFICIAL_SCENES = 300
OFFICIAL_SAMPLE_SEEDS = (0, 2, 3)
OFFICIAL_TARGET_COUNT = 4
OFFICIAL_HORIZON = 1795
# Evaluator defaults the protocol relies on. They are not passed (the README commands do not
# pass them either) but the aggregator checks that every report used them.
OFFICIAL_SPLIT = 'val'
OFFICIAL_START_SEED = 100000
OFFICIAL_TASK = dict(target_count=OFFICIAL_TARGET_COUNT, horizon=OFFICIAL_HORIZON, terminate_on_ground=False)

# Published baselines (assignment/planning/README.md, 300 scenes x seeds 0, 2, 3).
PUBLISHED_POLICY = 1.27
PUBLISHED_PLANNER = 1.41
COMPUTE_LIMIT = 3.0  # mean agent_s per episode relative to the official baseline planner, same GPU

GOAL_KINDS = ('goal', 'sequential', 'elite', 'mppi', 'mppi_noise')

# Commits whose evaluator, agents, policy sampler, simulator and task code were checked to behave
# identically to this branch for the listed kinds (static diff, 2026-12-11). Imported reports must
# come from one of these. f37177e: Jilu's PR #7 evaluations; it differs only by the opt-in
# policy_amp flag (off by default = fp32, as here) and in training-only files.
EQUIVALENT_EVALUATOR_COMMITS = {
    'f37177ea08120a21902b5ab94015d6c49b6dd9f5': ('df', 'goal'),
    '9f3b2853e1d6965004dde35ac1195adfeba36b56': ('df', 'goal'),
    '8c17e0c541c59ec233944d5735b37ac3b1ec332e': ('df', 'goal'),
    '044c227ac1630b6e886dcd922f2778ec2381b54a': ('df',) + GOAL_KINDS,
}

# Artifact key -> (default path relative to the data root, expected SHA256 or None).
# Hashes: Hugging Face LFS etags for the released files (revision 4719eb8) and the s4a
# checkpoint hash recorded in presentation_evidence/s4a-planners-full-w8/manifest.json.
ARTIFACTS = {
    'official_policy': ('checkpoints/policy/df-smwm-c1-sigma04/policy.pt',
                        '8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3'),
    's4a_policy': ('assignment/training/shared_data/step-010000.pt',
                   '97ee842d087d37b3e569c7de6ceac0634a785f415b6c2bdd888ef037f4ffb338'),
    'world_model': ('checkpoints/jepa/smwm-c3/model.pt',
                    '26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'),
    'goals': ('dataset/goals/scripted-val300-every80/goals.npz',
              '806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965'),
}

# Agent keyword arguments. The official ones are copied from the Stage 5 README commands;
# the s4a ones from PR #7 (policy only) and scripts/run_s4a_planners.py (planners).
# n_steps=10 and lag=0 are the agent defaults and identical to the s4a screen.
OFFICIAL_POLICY_KW = {"generate": 16, "execute": 1}
OFFICIAL_PLANNER_KW = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}
S4A_POLICY_KW = {"generate": 16, "execute": 1, "noise_scale": 0.5}
S4A_GOAL_KW = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "noise_scale": 0.5}


@dataclass(frozen=True)
class EvalConfig:
    name: str           # output directory name
    label: str          # rubric letter used in the README and tables
    kind: str           # evaluator --kind
    policy: str         # ARTIFACTS key of the policy checkpoint
    agent: dict         # evaluator --configs JSON object
    planner: str        # human-readable planner description
    candidates: str     # policy decodes scored per replanning step
    role: str
    evidence: str
    required: bool = True

    @property
    def uses_goals(self):
        return self.kind in GOAL_KINDS

    @property
    def timing_compared(self):
        """Every configuration's agent_s is compared with the official baseline planner's, so every
        configuration is timing-locked (same GPU, GPU count and workers as that baseline). A ratio
        from any other conditions is reported as unavailable, including for policy-only runs."""
        return True

    @property
    def noise_scale(self):
        return float(self.agent.get('noise_scale', 1.0))

    def configs_json(self):
        return json.dumps(self.agent, separators=(',', ':'))


CONFIGS = [
    EvalConfig(
        name='official_planner', label='A', kind='goal', policy='official_policy', agent=OFFICIAL_PLANNER_KW,
        planner='GoalPlanningAgent, best of 16, tau 0.25 (original)', candidates='16',
        role='Official baseline planner. Denominator of the compute ratio; must share GPU and workers '
             'with every planner it is compared to.',
        evidence='Published 1.41 (README row 2). Local 16-scene x 3-seed check 1.417 (mppi_report.md).'),
    EvalConfig(
        name='s4a_policy', label='B', kind='df', policy='s4a_policy', agent=S4A_POLICY_KW,
        planner='none (LatentPolicyAgent, one sample)', candidates='1',
        role="Jilu's best trained policy without world-model ranking (Experiment A, without WM). "
             'Also the best verified configuration (E): no separate run needed.',
        evidence='PR #7: 2.73 mean boxes, 300 scenes, sample seed 0 only, noise_scale 0.5.'),
    EvalConfig(
        name='s4a_goal16', label='C', kind='goal', policy='s4a_policy', agent=S4A_GOAL_KW,
        planner='GoalPlanningAgent, best of 16, tau 0.25 (original)', candidates='16',
        role='Same policy and inference settings as B plus the original world-model ranking '
             '(Experiment A, with WM). Proposed final configuration.',
        evidence='s4a screen (32 scenes, seed 0): 2.594 vs policy-only 1.969, +0.625 [+0.062, +1.188], '
                 '16/6/10; the only planner whose CI excludes zero.'),
    EvalConfig(
        name='s4a_elite32', label='D', kind='elite', policy='s4a_policy',
        agent=dict(S4A_GOAL_KW, elites=4, per_elite=4, sigma=0.3, control_extra=0),
        planner='EliteNoiseRefinementAgent, 16 + 4x4 refined noises', candidates='32',
        role='Optional experiment: same policy plus the planner modification with the best matched evidence.',
        evidence='Official policy, held-out 16 scenes, seed 0: +0.312 [-0.25, +0.94] vs best-of-16. '
                 's4a screen: -0.219 [-0.594, +0.156] vs goal16, +0.406 vs policy-only. Its agent_s was '
                 '2.7x that of s4a goal16 (not of the official planner), so 3x compliance is unknown.',
        required=False),
    EvalConfig(
        name='s4a_sequential16', label='D2', kind='sequential', policy='s4a_policy', agent=S4A_GOAL_KW,
        planner='SequentialSubgoalPlanningAgent, best of 16 (sequential scoring)', candidates='16',
        role='Alternative D: same compute as C, different selection rule.',
        evidence='s4a screen: -0.156 [-0.625, +0.344] vs goal16 (7/15/10), +0.469 vs policy-only, 1.03x goal16 time. '
                 'Official policy, 5 scenes: -0.4.', required=False),
    EvalConfig(
        name='s4a_noise_mppi', label='D3', kind='mppi_noise', policy='s4a_policy',
        agent=dict(S4A_GOAL_KW, samples=16, iters=1, sigma=0.5, sigma_decay=0.5, lam=0.1, select='min'),
        planner='NoiseMPPIAgent, 16 + 16 noise proposals', candidates='32 (+1)',
        role='Optional experiment: highest point estimate over policy-only; its compute ratio is unmeasured.',
        evidence='s4a screen: -0.031 [-0.625, +0.594] vs goal16, +0.594 vs policy-only; agent_s 4.7x s4a goal16 '
                 '(not the official planner). '
                 'Official policy: -0.50 vs baseline planner (PR #6).', required=False),
    EvalConfig(
        name='official_policy', label='R', kind='df', policy='official_policy', agent=OFFICIAL_POLICY_KW,
        planner='none (LatentPolicyAgent, one sample)', candidates='1',
        role='Official baseline policy (published 1.27). Optional same-hardware reference.',
        evidence='Published 1.27 (README row 1); PR #7 measured 1.25 on seed 0.', required=False),
]
BY_NAME = {c.name: c for c in CONFIGS}
REQUIRED = [c.name for c in CONFIGS if c.required]
KIND_DESCRIPTIONS = {c.kind: c.planner for c in CONFIGS}


def resolve(names):
    """Expand 'required' (A, B, C) and validate names, keeping registry order. Optional
    experiments (D, D2, D3, R) run only when named explicitly; there is no 'all'."""
    wanted = set()
    for n in names:
        if n == 'required':
            wanted.update(REQUIRED)
        elif n in BY_NAME:
            wanted.add(n)
        else:
            raise SystemExit(f"unknown configuration {n!r}; choose from: required, {', '.join(BY_NAME)}")
    return [c for c in CONFIGS if c.name in wanted]
