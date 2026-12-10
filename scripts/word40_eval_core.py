"""Prompt-only evaluation bookkeeping. Nothing here performs or trains inference."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import time

ROOT=Path(__file__).resolve().parents[1]
CANDIDATE=ROOT/'results/evaluation/accuracy_sprint/run_20261206_v1/words/fixed_ensemble_probe/candidate_selected.json'
APPROVAL=ROOT/'results/evaluation/asl_citizen_approval/approval_v1_20261114T180148Z_dc351af0/approved_vocabulary.csv'
PREVIEWS=ROOT/'results/evaluation/asl_citizen_review_package/review40_v1_20261114T095619Z_cf6c67a9/review_manifest.csv'
PREFERRED=ROOT/'results/evaluation/asl_citizen_final_review/final_v1_20261114T175202Z_e4953240/final_review_selections.csv'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic_json(path,data):
    temporary=path.with_name(path.name+'.'+str(time.time_ns())+'.tmp')
    with temporary.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)
    # Windows readers can briefly deny replacement; retain the temp if retries fail.
    for attempt in range(7):
        try:temporary.replace(path);return
        except PermissionError:
            if attempt==6:raise
            time.sleep(.025*2**attempt)


def select_reference(word,approval,previews,preferred):
    a=next(r for r in approval if r['concept']==word)
    if a['approval_status']!='USER_APPROVED_FOR_INITIAL_TRAINING':raise ValueError('Vocabulary mapping not approved: '+word)
    candidates=[r for r in preferred if r['concept']==word] or [r for r in previews if r['concept']==word and r['citizen_gloss']==a['citizen_gloss']]
    if len(candidates)!=1:raise ValueError('Ambiguous/missing exact reference: '+word)
    r=candidates[0]
    if r['split'].lower()!='train' or r['citizen_gloss']!=a['citizen_gloss'] or r['asl_lex_code']!=a['asl_lex_code']:raise ValueError('Reference must match approved TRAIN gloss/code')
    if a.get('preferred_preview_video_id') and r['source_video_id']!=a['preferred_preview_video_id']:raise ValueError('Preferred preview identity mismatch')
    return dict(word=word,gloss=r['citizen_gloss'],asl_lex_code=r['asl_lex_code'],video_id=r['source_video_id'],signer_id=r['signer_id'],
                split='train',path=r.get('source_path') or r['absolute_mp4_path'],sha256=r.get('source_sha256') or r['sha256'])


def references(names):
    a,p,f=csv_rows(APPROVAL),csv_rows(PREVIEWS),csv_rows(PREFERRED)
    if len(a)!=40 or {r['concept'] for r in a}!=set(names):raise ValueError('Approved vocabulary differs from model labels')
    result={}
    for word in names:
        row=select_reference(word,a,p,f);path=Path(row['path']).resolve()
        if not path.is_relative_to((ROOT/'dataset/asl_citizen').resolve()) or not path.is_file() or sha(path)!=row['sha256']:raise ValueError('Practice reference integrity failure: '+word)
        result[word]=row
    return result


def make_plan(names,seed=70,repetitions=1):
    if len(names)!=len(set(names)) or repetitions<1:raise ValueError('Unique labels and positive repetitions required')
    practice=[dict(trial_id=f'p{i+1:03}',phase='practice',expected_word=w) for i,w in enumerate(names)]
    words=list(names)*repetitions;random.Random(seed).shuffle(words)
    scored=[dict(trial_id=f's{i+1:03}',phase='scored',expected_word=w) for i,w in enumerate(words)]
    return practice+scored


def judge(trial,event,attempt=1):
    """Compare AFTER inference. Never changes the prediction or its confidence."""
    raw=event.get('predicted_label');accepted=event.get('accepted') is True
    raw_correct=raw==trial['expected_word'];correct=accepted and raw_correct
    return dict(trial,attempt=attempt,event=event,raw_prediction=raw,confidence=event.get('confidence'),accepted=accepted,
                raw_correct=bool(raw_correct),correct=bool(correct),result='CORRECT' if correct else 'INCORRECT' if accepted else 'REJECTED')


def summarize(rows,names,planned):
    scored=[r for r in rows if r['phase']=='scored'];ids=[r['trial_id'] for r in scored]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate scored attempt: never silently select the best retry')
    accepted=sum(r['accepted'] for r in scored);correct=sum(r['correct'] for r in scored);raw=sum(r['raw_correct'] for r in scored)
    n=len(scored);per_word=[];columns=list(names)+['<REJECTED>'];raw_columns=list(names)+['<NO_PREDICTION>']
    confusion={w:Counter() for w in names};raw_confusion={w:Counter() for w in names}
    for word in names:
        group=[r for r in scored if r['expected_word']==word];count=len(group);a=sum(r['accepted'] for r in group);c=sum(r['correct'] for r in group)
        per_word.append(dict(word=word,trials=count,accepted=a,rejected=count-a,correct=c,raw_correct=sum(r['raw_correct'] for r in group),
                             accuracy=c/count if count else None,raw_accuracy=sum(r['raw_correct'] for r in group)/count if count else None,
                             coverage=a/count if count else None,accepted_only_accuracy=c/a if a else None))
        for r in group:
            confusion[word][r['raw_prediction'] if r['accepted'] and r['raw_prediction'] in names else '<REJECTED>']+=1
            raw_confusion[word][r['raw_prediction'] if r['raw_prediction'] in names else '<NO_PREDICTION>']+=1
    weakest=[r['word'] for r in sorted([r for r in per_word if r['trials']],key=lambda r:(r['accuracy'],r['raw_accuracy'],r['word'])) if r['accuracy']<1]
    return dict(scope='PROMPTED_SINGLE_OWNER_WEBCAM_DEVELOPMENT; ASL execution not independently verified',planned_scored_trials=planned,
        completed_scored_trials=n,complete=n==planned,practice_attempts=sum(r['phase']=='practice' for r in rows),
        correct=correct,accepted=accepted,rejected=n-accepted,accuracy=correct/n if n else None,raw_accuracy=raw/n if n else None,
        coverage=accepted/n if n else None,accepted_only_accuracy=correct/accepted if accepted else None,
        per_word=per_word,confusion_columns=columns,raw_confusion_columns=raw_columns,
        confusion={w:dict(confusion[w]) for w in names},raw_confusion={w:dict(raw_confusion[w]) for w in names},weakest_words=weakest,
        verified_asl_accuracy=None,unseen_signer_verified=False,trained_on_session=False,
        limitations='Rejections, skips and interrupted attempted recordings count as failures. Unattempted trials are excluded until attempted; partial results are labelled incomplete. One trial/word is a binary outcome, not a reliable classwise estimate.')


def attempt_key(row):
    return f'{row["trial_id"]}_a{row.get("attempt",1):03}'


def manual_metrics(rows,manual):
    decisions=[manual[attempt_key(r)]['manual_correct'] for r in rows if attempt_key(r) in manual]
    yes=sum(v is True for v in decisions);no=sum(v is False for v in decisions)
    return dict(manual_reviewed=yes+no,manual_accepted=yes,manual_rejected=no,
                manual_acceptance_rate=yes/(yes+no) if yes+no else None,
                manual_review_coverage=(yes+no)/len(rows) if rows else None)


def record_manual(folder,row,key,manual):
    """Manual opinion is a sidecar, never an edit of an inference record."""
    if key not in ('y','x'):raise ValueError('Use Y or X for prediction correctness')
    if key=='y' and not row.get('raw_prediction'):
        return 'No raw prediction was produced; nothing to confirm. X or N is available.'
    decision=dict(manual_correct=key=='y',manual_acceptance=key=='y',key=key.upper(),time_ns=time.time_ns(),
                  scope='Human judgment only; automatic and prompt scores unchanged')
    events=folder/'manual_review_events';events.mkdir(exist_ok=True)
    atomic_json(events/f'{attempt_key(row)}_{decision["time_ns"]}.json',decision)
    manual[attempt_key(row)]=decision;atomic_json(folder/'manual_reviews.json',manual)
    return 'Manual prediction '+('CONFIRMED' if key=='y' else 'INCORRECT')+' saved; automatic score unchanged.'


def prediction_text(row):
    if not row:return 'RAW TOP-1: awaiting prediction'
    confidence=row.get('confidence')
    score=f'{confidence:.1%}' if confidence is not None else 'N/A'
    diagnostic=' (diagnostic only)' if row.get('event',{}).get('raw_diagnostic_only') else ''
    return f'RAW TOP-1: {row.get("raw_prediction") or "UNAVAILABLE"}{diagnostic} | confidence {score} | AUTO: {row["result"]}'


def save_reports(folder,rows,names,plan,reviews,manual=None):
    manual=manual or {}
    summary=summarize(rows,names,sum(t['phase']=='scored' for t in plan))
    summary.update(manual_metrics([r for r in rows if r['phase']=='scored'],manual))
    summary['practice_manual_review']=manual_metrics([r for r in rows if r['phase']=='practice'],manual)
    summary['raw_top1_accuracy']=summary['raw_accuracy']
    summary['automatic_accepted_accuracy']=summary['accepted_only_accuracy']
    summary['automatic_acceptance_rate']=summary['coverage']
    summary['manual_policy']='Y/X judgments are not scored accuracy; denominator is manually reviewed scored trials only. A/U describes signing execution separately.'
    for entry in summary['per_word']:
        entry.update(manual_metrics([r for r in rows if r['phase']=='scored' and r['expected_word']==entry['word']],manual))
    summary['execution_reviews']=dict(Counter(reviews.get(r['trial_id'],'unreviewed') for r in rows if r['phase']=='scored'))
    atomic_json(folder/'summary.json',summary)
    def csvwrite(name,values,keys):
        tmp=folder/(name+'.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(values)
        tmp.replace(folder/name)
    csvwrite('per_word_accuracy.csv',summary['per_word'],list(summary['per_word'][0]))
    for filename,key,colkey in [('confusion_matrix.csv','confusion','confusion_columns'),('raw_confusion_matrix.csv','raw_confusion','raw_confusion_columns')]:
        cols=summary[colkey];values=[dict(expected_word=w,**{c:summary[key][w].get(c,0) for c in cols}) for w in names]
        csvwrite(filename,values,['expected_word']+cols)
    fields=['trial_id','attempt','phase','expected_word','raw_prediction','confidence','raw_correct','accepted','correct','result','manual_correct','manual_acceptance','execution_review','status','reason']
    def flatten(r):return {**{k:r.get(k) for k in fields if k not in ('execution_review','status','reason','manual_correct','manual_acceptance')},
        'manual_correct':manual.get(attempt_key(r),{}).get('manual_correct'),
        'manual_acceptance':manual.get(attempt_key(r),{}).get('manual_acceptance'),
        'execution_review':reviews.get(r['trial_id'],'unreviewed'),'status':r['event'].get('status'),'reason':r['event'].get('reason',r['event'].get('error',''))}
    csvwrite('practice_trials.csv',[flatten(r) for r in rows if r['phase']=='practice'],fields)
    csvwrite('scored_trials.csv',[flatten(r) for r in rows if r['phase']=='scored'],fields)
    csvwrite('rejected_predictions.csv',[flatten(r) for r in rows if r['phase']=='scored' and not r['accepted']],fields)
    return summary
