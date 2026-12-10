"""Task-window diagnostics, independent of candidate generation or scoring."""
import numpy as np
from assignment.training.planning.sarah.experiments.core.metrics import best_set, ranking_correlation


def rank_changes(earlier,later):
    earlier,later=np.asarray(earlier),np.asarray(later)
    i,j=np.triu_indices(len(earlier),1)
    a=np.sign(earlier[i]-earlier[j])
    b=np.sign(later[i]-later[j])
    comparable=(a!=0)&(b!=0)
    return dict(
        pair_relation_changed_fraction=float(np.mean(a!=b)) if len(a) else 0.,
        newly_distinguished_pair_fraction=float(np.mean((a==0)&(b!=0))) if len(a) else 0.,
        strict_reversal_fraction=float(np.mean(a[comparable]!=b[comparable])) if comparable.any() else None,
        rank_correlation=ranking_correlation(earlier,later))


def window_metrics(counts,heights,retained,initial,selected,windows,predicted_scores=None):
    counts,heights,retained=map(np.asarray,(counts,heights,retained))
    n=len(counts)
    if not 0<=selected<n or counts.shape!=heights.shape or counts.shape!=retained.shape:
        raise ValueError("Invalid selection or physical trace shapes")
    if not np.all(counts[:,0]==initial):
        raise ValueError("Candidate initial counts differ")
    state_rows,candidate_rows=[],[]
    original=counts[:,int(round(min(windows)*10))]
    previous=original
    for seconds in sorted(windows):
        t=int(round(seconds*10))
        if t>=counts.shape[1]:
            raise ValueError("Window exceeds recorded trajectory")
        final=counts[:,t]
        tied=best_set(final,maximize=True)
        informative=len(np.unique(final))>=2
        row=dict(seconds=seconds,initial_count=int(initial),distinct_outcomes=len(np.unique(final)),
                 informative=informative,selected_index=int(selected),
                 oracle_index=int(np.argmax(final)),oracle_ties=tied.tolist(),
                 oracle_agreement=bool(selected in tied),
                 oracle_agreement_informative=bool(selected in tied) if informative else None,
                 selected_count=int(final[selected]),oracle_count=int(final.max()),
                 regret=int(final.max()-final[selected]),
                 improving_fraction=float(np.mean(final>initial)),
                 decreasing_fraction=float(np.mean(final<initial)),
                 transient_loss_fraction=float(np.mean(counts[:,:t+1].min(1)<initial)),
                 mean_final_count=float(final.mean()),mean_maximum_count=float(counts[:,:t+1].max(1).mean()),
                 predicted_task_rank_correlation=ranking_correlation(-np.asarray(predicted_scores),final)
                 if predicted_scores is not None else None,
                 **{"vs_8s_"+k:v for k,v in rank_changes(original,final).items()},
                 **{"vs_previous_"+k:v for k,v in rank_changes(previous,final).items()})
        state_rows.append(row)
        for c in range(n):
            improvements=np.flatnonzero(counts[c,:t+1]>initial)
            candidate_rows.append(dict(seconds=seconds,candidate=c,initial_count=int(initial),
                 final_count=int(final[c]),maximum_count=int(counts[c,:t+1].max()),
                 minimum_count=int(counts[c,:t+1].min()),improves=bool(final[c]>initial),
                 decreases=bool(final[c]<initial),count_loss=bool(np.any(counts[c,:t+1]<initial)),
                 first_improvement_seconds=float(improvements[0]/10) if len(improvements) else None,
                 final_height_m=float(heights[c,t]),maximum_height_m=float(heights[c,:t+1].max()),
                 initial_members_retained=int(retained[c,t]),selected=(c==selected)))
        previous=final
    return state_rows,candidate_rows


def aggregate(rows):
    groups=[]
    for seconds in sorted({r["seconds"] for r in rows}):
        g=[r for r in rows if r["seconds"]==seconds]
        informative=[r for r in g if r["informative"]]
        mean=lambda key,rs=g:float(np.mean([r[key] for r in rs])) if rs else None
        groups.append(dict(seconds=seconds,states=len(g),informative_states=len(informative),
                     informative_fraction=len(informative)/len(g),
                     mean_distinct_outcomes=mean("distinct_outcomes"),
                     improving_fraction=mean("improving_fraction"),
                     decreasing_fraction=mean("decreasing_fraction"),
                     oracle_agreement=mean("oracle_agreement"),
                     informative_oracle_agreement=mean("oracle_agreement",informative),
                     mean_regret=mean("regret"),
                     changed_pair_fraction=mean("vs_8s_pair_relation_changed_fraction")))
    return groups


def select_window(groups,threshold=.5):
    return next((g["seconds"] for g in sorted(groups,key=lambda g:g["seconds"])
                 if g["informative_fraction"]>=threshold),None)
