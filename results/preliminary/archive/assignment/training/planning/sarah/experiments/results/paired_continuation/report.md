# Paired continuation from candidate 5's eight-second endpoint

## Result
The unchanged world-model planner did not improve final connected-tower count
in this single paired case. Both arms finish at one counted box at 24s.

| Continuation | Count at 8s | Count at 16s | Count at 24s | First count drop |
|---|---:|---:|---:|---:|
| Saved policy-only actions, exactly replayed | 2 | 2 | 1 | 21.3s |
| Unchanged GoalPlanningAgent, closed-loop | 2 | 2 | 1 | 22.4s |

The planner delays the metric transition by 1.1s; this is not an established
performance improvement or a population estimate.

## What caused the recorded count transition?
In the policy arm, upper object 2 receives four hand contacts at 21.3s. Its support
edge from base object 1 remains present throughout the full continuation. Its center
z changes from 0.082468m to 0.082786m at the transition and is 0.081760m at 24s.
No upper-object ground contact is recorded. Thus the count loss at 21.3s is supported
as a hand-contact exclusion from the hands-free tower metric, not a physical fall.

The planner arm similarly loses count when upper object 2 receives two hand contacts
at 22.4s while still supported. The support edge subsequently disappears at 23.2s,
while the upper object's center rises to 0.099341m by 24s and hand contact persists.
No ground contact is recorded. This is consistent with upward manipulation/lifting;
the data does not establish the controller's intent. Neither arm demonstrates a
tower-collapse event at its count-drop time.

These new observations resolve a missing physical distinction in the earlier
offline report. Count alone conflated touching a supported box with loss of stacking.

## Protocol and validation
Only state s100038-r0-t00630-timing, candidate 5, and one continuation seed were used.
Original saved actions replay the identical first eight seconds. Initial-state
physics/RGB replay and all first-eight-second latent observations match existing
artifacts exactly. Both arms restore the same full MjData snapshot at the endpoint.
The policy control is exact replay of previously sampled continuation actions;
its count, height and initial-member retention traces match the previous run exactly.
This replay adds contact/pose/support logging without repeating policy inference.

Planner observation/action histories were reconstructed from the saved real context
and the executed candidate blocks, without inserting the endpoint twice. The original
goal sequence and subgoal state were restored, then advanced normally through the
forced prefix and continuation. Goal indices during replanning were 7 and 8.
The planner uses the original pretrained checkpoints and original parameters:
16 candidates, eight-second model predictions, execute one 0.5s block per decision.
There are 32 planner decisions from 8 to 24 seconds.

The planner RNG starts at the saved continuation seed. Policy and planner consume
different random draws and have different candidate counts; matching the seed is
not an identical-proposal comparison. This compares complete baseline controllers,
including normal goal progression, rather than isolating one score component.

No baseline code, checkpoint, training code or earlier artifacts were modified.
No training, additional states, seed sweep, commits or pushes were performed.
The run took 33.495s internally, including replay/setup; planner continuation
took 13.870s and saved policy-action replay 0.289s.

## Implication
This case does not justify attributing the original one-box regret to poor
eight-second world-model prediction or assuming that replanning fixes it.
Both controllers re-contact the upper box; the hands-free metric drops immediately.
Before changing model training or scoring, distinguish support preservation,
hands-free count and actual object loss in planner evaluation. A broader claim
about controller quality would require more cases, but no additional run is launched.

## Artifacts and reproduction
- paired-outcomes.png: count, upper-box contacts and vertical position.
- timeline.csv and event-evidence.json: compact numeric comparison.
- policy_replay.npz and world_model_planner.npz: every control-step object's
  pose, velocity, bounds, contacts, support, tower membership and actions.
- world_model_planner-decisions.json: selected indices, goal indices and scores.
- endpoint.npz, manifest.json, summary.json: endpoint, provenance and validation.

Command from repository root:
python -m assignment.training.planning.sarah.experiments.paired_continuation

Use the existing WSL virtual environment. The script refuses to overwrite output.
Generated artifacts are Git-ignored.
