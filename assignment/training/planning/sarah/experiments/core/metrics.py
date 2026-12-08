"""Pure NumPy diagnostics. Goal distances are sums; prediction MSE averages features."""
import numpy as np

TIE_ATOL = 1e-6
TIE_RTOL = 1e-5


def best_set(values, maximize=False):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite score vector")
    best = values.max() if maximize else values.min()
    return np.flatnonzero(np.isclose(values, best, atol=TIE_ATOL, rtol=TIE_RTOL))


def ranks(values):
    """Average ranks, grouping numerically tied values against each group's first."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    first = 0
    while first < len(order):
        last = first + 1
        while last < len(order) and np.isclose(
                values[order[last]], values[order[first]], atol=TIE_ATOL, rtol=TIE_RTOL):
            last += 1
        out[order[first:last]] = (first + last - 1) / 2
        first = last
    return out


def ranking_correlation(a, b):
    ra, rb = ranks(a), ranks(b)
    if len(ra) < 2 or np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def diagnose(predicted, actual, goal, counts, heights, initial, selected=None, predicted_scores=None):
    """counts/heights include t=0 then every CONTROL step; latents end each block."""
    predicted = np.asarray(predicted, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    counts, heights = np.asarray(counts), np.asarray(heights)
    if predicted.shape != actual.shape or predicted.ndim != 3:
        raise ValueError("Latents must both have shape (candidates, future_blocks, features)")
    n, horizon, _ = predicted.shape
    if counts.shape != heights.shape or counts.shape != (n, horizon * 5 + 1):
        raise ValueError("Physical traces must include t=0 and all five steps per block")
    if not all(np.isfinite(x).all() for x in (predicted, actual, goal, counts, heights)):
        raise ValueError("Non-finite model or simulator output")
    if not np.all(counts[:, 0] == initial):
        raise ValueError("Candidate initial counts differ")
    mse = np.square(predicted - actual).mean(-1)
    pg = (np.square(predicted[:, -1] - goal).sum(-1) if predicted_scores is None
          else np.asarray(predicted_scores, np.float32))
    if pg.shape != (n,) or not np.isfinite(pg).all():
        raise ValueError("Predicted scores must be a finite vector of length N")
    ag = np.square(actual[:, -1] - goal).sum(-1)
    model = int(np.argmin(pg))
    if selected is not None and model != selected:
        raise ValueError("Recomputed model choice differs from the baseline choice")
    final = counts[:, -1]
    goal_best, task_best = best_set(ag), best_set(final, maximize=True)
    gi, ti = int(np.argmin(ag)), int(np.argmax(final))
    # Regrets use the exact extrema; tolerance only controls tie-aware agreement.
    per_state = dict(
        initial_count=int(initial), horizon_blocks=horizon, candidates=n,
        model_index=model, goal_oracle_index=gi, task_oracle_index=ti,
        model_ties=best_set(pg).tolist(),
        model_goal_oracle_overlap=bool(np.intersect1d(best_set(pg), goal_best).size),
        model_task_oracle_overlap=bool(np.intersect1d(best_set(pg), task_best).size),
        goal_oracle_ties=goal_best.tolist(), task_oracle_ties=task_best.tolist(),
        goal_agreement=bool(model in goal_best), task_agreement=bool(model in task_best),
        goal_oracles_share_task_best=bool(np.intersect1d(goal_best, task_best).size),
        goal_selected_task_count=int(final[gi]),
        selected_goal_distance=float(ag[model]), oracle_goal_distance=float(ag[gi]),
        goal_regret=float(ag[model] - ag[gi]),
        selected_task_count=int(final[model]), oracle_task_count=int(final[ti]),
        task_regret=int(final[ti] - final[model]),
        improving_count=int(np.sum(final > initial)),
        improving_fraction=float(np.mean(final > initial)),
        any_improvement=bool(np.any(final > initial)),
        final_mse=float(mse[:, -1].mean()), mean_mse=float(mse.mean()),
        ranking_correlation=ranking_correlation(pg, ag),
        mse_by_step=mse.mean(0).tolist(),
    )
    per_candidate = []
    for c in range(n):
        per_candidate.append(dict(
            candidate=c, predicted_goal_distance=float(pg[c]), actual_goal_distance=float(ag[c]),
            predicted_rank=float(ranks(pg)[c]), actual_rank=float(ranks(ag)[c]),
            final_mse=float(mse[c, -1]), mean_mse=float(mse[c].mean()),
            mse_by_step=mse[c].tolist(), final_count=int(final[c]),
            maximum_count=int(counts[c].max()), minimum_count=int(counts[c].min()),
            count_loss=bool(np.any(counts[c] < initial)),
            final_height_m=float(heights[c, -1]), maximum_height_m=float(heights[c].max()),
            improves=bool(final[c] > initial),
        ))
    return per_state, per_candidate


def scene_summary(records, key, bootstrap=1000, seed=0):
    """Equal weight per scene; all policy seeds/states within that scene stay clustered."""
    groups = {}
    for r in records:
        if r.get(key) is not None:
            groups.setdefault(r["scene"], []).append(float(r[key]))
    values = np.array([np.mean(groups[k]) for k in sorted(groups)])
    if not len(values):
        return dict(mean=None, sd=None, ci95=None, scenes=0)
    ci = None
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        samples = rng.choice(values, (bootstrap, len(values)), replace=True).mean(1)
        ci = np.quantile(samples, [.025, .975]).tolist()
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values)>1 else None,
                ci95=ci, scenes=len(values))
