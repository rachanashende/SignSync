"""Metric primitives; no predictions, normalization, model selection or data reads."""


def edit_distance(reference,hypothesis):
    previous=list(range(len(hypothesis)+1))
    for i,token in enumerate(reference,1):
        current=[i]
        for j,predicted in enumerate(hypothesis,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(token!=predicted)))
        previous=current
    return previous[-1]


def sequence_metrics(references,hypotheses,unit='characters'):
    if len(references)!=len(hypotheses) or unit not in ('characters','words'):raise ValueError('Aligned references/hypotheses and supported unit required')
    total=errors=exact=0
    for reference,hypothesis in zip(references,hypotheses):
        a,b=(list(reference),list(hypothesis)) if unit=='characters' else (reference.split(),hypothesis.split())
        total+=len(a);errors+=edit_distance(a,b);exact+=reference==hypothesis
    return dict(unit=unit,reference_units=total,edits=errors,error_rate=errors/total if total else None,
        exact_match=exact/len(references) if references else None,sequences=len(references),
        normalization='NONE: caller must freeze normalization before evaluation; repeats/case/punctuation preserved')
