# Paired continuation comparison

Identical original eight-second candidate; saved policy actions versus unchanged world-model planner.
One state and one seed. Count excludes hand-contact objects; count loss alone does not prove falling.

| Arm | Count 8s | Count 16s | Count 24s | Recorded transitions |
|---|---|---|---|---|
| policy_replay | 2 | 2 | 1 | [(21.3, 1)] |

policy_replay: at 21.3s object 2 leaves counted membership; hand contacts=4, supporting objects=[1], center z=0.082786m.

| world_model_planner | 2 | 2 | 1 | [(22.4, 1)] |

world_model_planner: at 22.4s object 2 leaves counted membership; hand contacts=2, supporting objects=[1], center z=0.082460m.

