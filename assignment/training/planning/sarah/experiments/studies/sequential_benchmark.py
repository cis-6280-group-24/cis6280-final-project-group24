"""Run the bounded paired Stage 5 smoke benchmark; never trains or downloads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def report(out):
    """Summarize existing Stage 5 reports without running models or simulation."""
    out = Path(out)
    reports = {}
    for path in (out/'benchmark').glob('*.json'):
        data = json.loads(path.read_text())
        reports[data['kind']] = data
    baseline, sequential = reports['goal'], reports['sequential']
    assert baseline['config'] == sequential['config']
    assert baseline['task'] == sequential['task']
    assert baseline['task']['horizon'] == 1795
    b = {r['scene_seed']: r for r in baseline['episodes']}
    s = {r['scene_seed']: r for r in sequential['episodes']}
    assert b.keys() == s.keys() and len(b) == 5
    rows = [dict(scene_seed=seed, baseline_peak=b[seed]['max_placed'],
                 sequential_peak=s[seed]['max_placed'],
                 difference=s[seed]['max_placed']-b[seed]['max_placed'],
                 baseline_steps=b[seed]['steps'], sequential_steps=s[seed]['steps'],
                 baseline_agent_s=b[seed]['agent_s'], sequential_agent_s=s[seed]['agent_s'],
                 changed=s[seed]['selection_changes'], decisions=s[seed]['selection_count']) for seed in b]
    with (out/'paired.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    changed = sum(r['changed'] for r in rows)
    decisions = sum(r['decisions'] for r in rows)
    delta = sum(r['difference'] for r in rows)/5
    lines = ['# Sequential subgoal five-scene smoke benchmark', '',
             'Descriptive paired results, policy seed 0; not statistical evidence of improvement.', '',
             '| Metric | Baseline | Sequential |', '|---|---:|---:|']
    lines.append(f"| Mean peak boxes | {baseline['summary']['mean_max_placed']} | {sequential['summary']['mean_max_placed']} |")
    for k in range(1, 5):
        key = f'placed>={k}'
        lines.append(f"| Reached at least {k} | {baseline['summary']['reached'][key]:.0%} | {sequential['summary']['reached'][key]:.0%} |")
    lines.append(f"| Grasp rate | {baseline['summary']['grasped']:.0%} | {sequential['summary']['grasped']:.0%} |")
    lines.append(f"| Total agent.step seconds | {sum(r['agent_s'] for r in b.values()):.1f} | {sum(r['agent_s'] for r in s.values()):.1f} |")
    lines.append(f"| Evaluation wall seconds | {baseline['wall_s']} | {sequential['wall_s']} |")
    lines += ['', f'Mean paired peak difference (sequential minus baseline): {delta:+.2f} boxes.',
              f'Sequential selected differently from terminal scoring on {changed}/{decisions} batches ({changed/decisions:.1%}).',
              f"Batches with at least one predicted arrival: {sum(r['arrival_batches'] for r in s.values())}/{decisions}.", '',
              '| Scene | Baseline peak | Sequential peak | Difference |', '|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['scene_seed']} | {row['baseline_peak']} | {row['sequential_peak']} | {row['difference']:+d} |")
    lines += ['', 'Candidate disagreement is measured at sequential-visited states on identical proposals, not across diverged episodes.',
              'Planning time includes observation encoding, candidate sampling and rollout; wall time also includes simulation and startup.',
              'Both variants use the full 1795-step limit with existing Stage 5 termination behavior, eight-second predictions, and frozen checkpoints.',
              'Peak count does not establish final retention; the five scenes and single policy seed cannot support general performance claims.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    policy = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
    model = 'checkpoints/jepa/smwm-c3/model.pt'
    goals = 'dataset/goals/scripted-val300-every80/goals.npz'
    paths = [policy, model, goals]
    manifest = dict(inputs={p: hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest() for p in paths},
                    commands=[], description='Five-scene paired smoke benchmark, policy seed 0')
    start = time.monotonic()
    for phase, scenes, horizon in [('smoke', 1, 10), ('benchmark', 5, 1795)]:
        for kind in ['goal', 'sequential']:
            command = [sys.executable, '-m', 'assignment.training.planning.evaluate', policy,
                       '--world-model', model, '--kind', kind, '--goals', goals,
                       '--scenes', str(scenes), '--horizon', str(horizon), '--sample-seeds', '0',
                       '--configs', '{"candidates":16,"generate":16,"execute":1,"tau":0.25}',
                       '--workers', '1', '--gpus', '0', '--out-dir', str(args.out/phase)]
            manifest['commands'].append(command)
            (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
            print(f'Starting {phase}: {kind}', flush=True)
            with (args.out/f'{phase}-{kind}.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f'Finished {phase}: {kind}', flush=True)
    manifest['wall_s'] = time.monotonic()-start
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(report(args.out))


if __name__ == '__main__':
    main()
