"""Experiment variants and suites for the world-model training study.

A variant is a strategy plus its objective options; every variant shares the common settings of
the launcher (data, init, batch, learning rate, horizon, seed). Names are stable directory names.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Variant:
    name: str
    strategy: str
    args: tuple = ()          # extra train_wm_strategies arguments
    note: str = ''
    tags: tuple = field(default_factory=tuple)

    def argv(self):
        return ['--strategy', self.strategy, *self.args]


LISTNET = ('--rank-loss', 'listnet', '--rank-states', '16', '--rank-candidates', '16')

VARIANTS = {v.name: v for v in [
    # Strategies with the plain (uniform) prediction loss.
    Variant('self', 'self', note='Stage 4 objective (control; how the released model was finetuned)'),
    Variant('teacher', 'teacher', note='Teacher forcing: one parallel predictor call per step'),
    Variant('scheduled-cosine', 'scheduled', ('--ss-schedule', 'cosine'),
            note='Scheduled sampling, cosine ramp 0 -> 1 over training'),
    Variant('scheduled-const50', 'scheduled', ('--ss-schedule', 'constant', '--ss-final', '0.5'),
            note='Scheduled sampling, fixed 50/50 mixture'),
    Variant('scheduled-sigmoid', 'scheduled', ('--ss-schedule', 'sigmoid'),
            note='Scheduled sampling, inverse-sigmoid ramp'),
    Variant('diffusion', 'diffusion', note='Simplified diffusion forcing (noisy history, deterministic prediction)'),
    Variant('diffusion-full', 'diffusion-full', ('--df-sample-steps', '10'),
            note='Full diffusion forcing; rollouts cost 10 predictor calls per step (planner too)'),
    # Horizon-weighted prediction losses.
    Variant('self-hlinear', 'self', ('--horizon-weight', 'linear'), note='Self forcing, weights proportional to t'),
    Variant('self-hfinal', 'self', ('--horizon-weight', 'final'), note='Self forcing, last step only'),
    Variant('teacher-hlinear', 'teacher', ('--horizon-weight', 'linear'), note='Teacher forcing, weights prop. to t'),
    # Ranking and combined objectives.
    Variant('self-rank', 'self', ('--objective', 'ranking', *LISTNET), note='Ranking loss only (ListNet)'),
    Variant('self-combined-0.1', 'self', ('--objective', 'combined', '--rank-weight', '0.1', *LISTNET),
            note='Self forcing MSE + 0.1 x ListNet'),
    Variant('self-combined-1', 'self', ('--objective', 'combined', '--rank-weight', '1', *LISTNET),
            note='Self forcing MSE + 1 x ListNet'),
    Variant('self-combined-pairwise', 'self',
            ('--objective', 'combined', '--rank-weight', '1', '--rank-loss', 'pairwise', '--rank-states', '16',
             '--rank-candidates', '16'), note='Self forcing MSE + 1 x pairwise logistic ranking'),
    Variant('teacher-combined-1', 'teacher', ('--objective', 'combined', '--rank-weight', '1', *LISTNET),
            note='Teacher forcing MSE + 1 x ListNet (ranking adds the open-loop rollouts)'),
]}

SUITES = {
    # Ordered by priority: if GPU time runs out, the first entries are the ones that matter most.
    'priority': ['self', 'teacher', 'scheduled-cosine', 'self-combined-1', 'self-hlinear', 'diffusion'],
    'full': list(VARIANTS),
    'objectives': ['self', 'self-hlinear', 'self-hfinal', 'self-rank', 'self-combined-0.1', 'self-combined-1',
                   'self-combined-pairwise'],
    'strategies': ['self', 'teacher', 'scheduled-cosine', 'scheduled-const50', 'scheduled-sigmoid', 'diffusion',
                   'diffusion-full'],
}

# Equal-compute reference: its step count at the extended length defines the time budget.
COMPUTE_REFERENCE = 'self'


def resolve(names):
    out = []
    for n in names:
        if n in SUITES:
            out += [x for x in SUITES[n] if x not in out]
        elif n in VARIANTS:
            if n not in out:
                out.append(n)
        else:
            raise SystemExit(f'unknown suite or variant {n!r}; suites: {sorted(SUITES)}, variants: {sorted(VARIANTS)}')
    return [VARIANTS[n] for n in out]
