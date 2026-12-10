"""Reproducible development diagnostics; NumPy only, no models/data on import."""
import math
import numpy as np

CONDITIONS = ('baseline','shift_left','shift_right','near','far','fast','slow',
              'idle_lead','idle_tail','occlude_left','occlude_right','incomplete')


def rate(values):
    return float(np.mean(values)) if len(values) else None


def percentile(values, q):
    return float(np.percentile(values,q)) if len(values) else None


def wilson(correct, total):
    if total<0 or correct<0 or correct>total:raise ValueError('Invalid success counts')
    if not total:return None
    z=1.96; p=correct/total; scale=1+z*z/total
    center=(p+z*z/(2*total))/scale
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/scale
    return [center-radius,center+radius]


def make_plan(labels, repeats=3, seed=42, conditions=None):
    if len(labels)!=len(set(labels)) or not labels or repeats<1:
        raise ValueError('Need unique labels and positive repeats')
    rng=np.random.default_rng(seed); rows=[]
    conditions=CONDITIONS if conditions is None else tuple(conditions)
    if not conditions or len(set(conditions))!=len(conditions) or 'baseline' not in conditions or any(c not in CONDITIONS for c in conditions):
        raise ValueError('Conditions must be unique, supported and include baseline')
    for rep in range(repeats):
        for label in labels:
            for condition in rng.permutation(conditions):
                rows.append(dict(trial_id=f't{len(rows)+1:04}',pair_id=f'{label}_r{rep+1}',
                    intended_label=label,condition=str(condition),repetition=rep+1))
        for condition in ('idle_nohands','idle_visiblehands'):
            rows.append(dict(trial_id=f't{len(rows)+1:04}',pair_id=f'idle_r{rep+1}',
                intended_label='NO_SIGN',condition=condition,repetition=rep+1))
    return rows


def feature_metrics(buffer, batch, slots, fallback, annotations):
    frames=list(buffer.frames); n=len(frames)
    if not n or len(annotations)!=n:raise ValueError('Annotation/frame alignment mismatch')
    times=np.array([t for t,_,_ in frames]); gaps=np.diff(times)
    masks=np.array([[ok and f[g+'_present'] for g in ('left_hand','right_hand','pose')]
                    for _,f,ok in frames],bool)
    real=batch[0,:,148]==1
    out=dict(frames=n,duration_s=buffer.duration,padding_rows=int((~real).sum()),
        measured_capture_fps=(n-1)/buffer.duration if n>1 and buffer.duration>0 else None,
        unique_selected_frames=len(set(int(i) for i in slots if i>=0)),
        selected_source_fraction=len(set(int(i) for i in slots if i>=0))/n,
        gap_p50_ms=percentile(gaps,50),gap_p95_ms=percentile(gaps,95),gap_max_ms=percentile(gaps,100),
        left_coverage=rate(masks[:,0]),right_coverage=rate(masks[:,1]),pose_coverage=rate(masks[:,2]),
        either_coverage=rate(masks[:,0]|masks[:,1]),both_coverage=rate(masks[:,0]&masks[:,1]),
        inference_failure_rate=rate([not ok for _,_,ok in frames]),
        selected_either_coverage=rate((batch[0,real,144]>0)|(batch[0,real,145]>0)),
        shoulder_fallback_fraction=fallback['fallback_frames']/max(1,int(real.sum())))
    scales=[];outside=[];shoulder_centers=[]
    for _,frame,ok in frames:
        if ok and frame['pose_present']:
            shoulders=frame['pose_landmarks'][[11,12],:2].astype(np.float64)
            scales.append(float(np.linalg.norm(shoulders[0]-shoulders[1])))
            shoulder_centers.append(shoulders.mean(axis=0))
        for side in ('left_hand','right_hand'):
            if ok and frame[side+'_present']:
                xy=frame[side+'_landmarks'][:,:2]
                outside.extend(np.any((xy<0)|(xy>1),axis=1).tolist())
    out.update(shoulder_scale_p50=percentile(scales,50),shoulder_scale_min=percentile(scales,0),
        hand_points_outside_fraction=rate(outside),
        shoulder_center_x=rate([p[0] for p in shoulder_centers]))
    known=[a['active'] for a in annotations if a['active'] is not None]
    out['annotated_rest_fraction']=rate([not v for v in known])
    out['activity_annotation_fraction']=len(known)/n
    for col,side in enumerate(('left','right')):
        visible=[i for i,a in enumerate(annotations) if a['active'] is True and a[side] is True]
        absent=[i for i,a in enumerate(annotations) if a['active'] is True and a[side] is False]
        out[side+'_active_visible_frames']=len(visible)
        out[side+'_visible_miss_rate']=rate([not masks[i,col] for i in visible])
        out[side+'_active_notvisible_frames']=len(absent)
        out[side+'_notvisible_detection_rate']=rate([masks[i,col] for i in absent])
    return out


def prediction_metrics(probabilities,names,intended,ready,threshold):
    p=np.asarray(probabilities)
    if p.shape!=(1,len(names)) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isclose(p.sum(),1,atol=1e-5,rtol=0):
        raise ValueError('Invalid diagnostic probability vector')
    order=np.argsort(-p[0],kind='stable')
    index=int(order[0]);confidence=float(p[0,index])
    accepted=bool(ready and confidence>=threshold)
    return dict(predicted_label=names[index],confidence=confidence,margin=float(confidence-p[0,order[1]]),
        top3=[names[int(i)] for i in order[:3]],raw_correct=names[index]==intended,
        accepted=accepted,accepted_correct=bool(accepted and names[index]==intended),
        idle_false_accept=bool(intended=='NO_SIGN' and accepted),
        idle_shadow_above_threshold=bool(intended=='NO_SIGN' and confidence>=threshold))


def aggregate(rows,names):
    """Report abstention coverage alongside accuracy; unknown/invalid never vanish."""
    signed=[r for r in rows if r['intended_label'] in names and r['condition']!='incomplete']
    idle=[r for r in rows if r['intended_label']=='NO_SIGN']
    predicted=[r for r in signed if r.get('predicted_label')]
    accepted=[r for r in signed if r.get('accepted')]
    correct=sum(bool(r.get('accepted_correct')) for r in signed)
    per_class={name:dict(n=sum(r['intended_label']==name for r in signed),
        correct=sum(r['intended_label']==name and bool(r.get('accepted_correct')) for r in signed)) for name in names}
    for name,stats in per_class.items():
        predicted_n=sum(bool(r.get('accepted')) and r.get('predicted_label')==name for r in signed)
        precision=stats['correct']/predicted_n if predicted_n else 0.
        recall=stats['correct']/stats['n'] if stats['n'] else None
        stats.update(precision=precision,recall=recall,
                     f1=2*precision*recall/(precision+recall) if recall is not None and precision+recall>0 else 0.)
    observed=[v['correct']/v['n'] for v in per_class.values() if v['n']]
    return dict(trials=len(rows),intended_sign_trials=len(signed),predictions=len(predicted),
        invalid_or_unpredicted=sum(not r.get('predicted_label') for r in rows),
        acceptance_coverage=len(accepted)/len(signed) if signed else None,
        intended_end_to_end_accuracy=correct/len(signed) if signed else None,
        conditional_accepted_accuracy=sum(bool(r.get('accepted_correct')) for r in accepted)/len(accepted) if accepted else None,
        macro_recall_observed_classes=rate(observed),missing_classes=[k for k,v in per_class.items() if not v['n']],
        macro_f1_observed_classes=rate([v['f1'] for v in per_class.values() if v['n']]),
        macro_f1_full_scope=rate([v['f1'] for v in per_class.values()]) if all(v['n'] for v in per_class.values()) else None,
        raw_top3_accuracy=sum(r['intended_label'] in r.get('top3',[]) for r in signed)/len(signed) if signed else None,
        raw_prediction_frequency={name:sum(r.get('predicted_label')==name for r in rows) for name in names},
        intended_accuracy_wilson_descriptive=wilson(correct,len(signed)),
        idle_trials=len(idle),idle_false_accept_rate=rate([bool(r.get('idle_false_accept')) for r in idle]),
        idle_shadow_above_threshold_rate=rate([bool(r.get('idle_shadow_above_threshold')) for r in idle]),
        idle_shadow_evaluable_trials=sum(bool(r.get('predicted_label')) for r in idle),
        idle_shadow_above_threshold_rate_evaluable=rate([bool(r.get('idle_shadow_above_threshold')) for r in idle if r.get('predicted_label')]),
        incomplete_false_accept_rate=rate([bool(r.get('accepted')) for r in rows if r['condition']=='incomplete']),
        model_inference_p50_ms=percentile([r['model_ms'] for r in rows if r.get('model_ms') is not None],50),
        model_inference_p95_ms=percentile([r['model_ms'] for r in rows if r.get('model_ms') is not None],95),
        stop_to_preview_p95_ms=percentile([r['stop_to_preview_ms'] for r in rows if r.get('stop_to_preview_ms') is not None],95),
        per_class=per_class,self_reported_not_expert_verified=True,
        uncertainty='Wilson is descriptive only; repeated trials/signers are clustered. No independent generalization claim.')
