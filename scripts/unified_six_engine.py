"""Automatic, experimental word/personal-sign/name stream; no prompt input.

Temporal rules and cross-model routing are engineering hypotheses, not learned
continuous ASL translation. English drafts never receive expected names/times.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from quick_six_core import descriptor
from quick_six_webcam import make_payload
from quick_six_mlp import load as load_six,event as six_event
from five_letter_core import LetterAccumulator,LETTERS


def choose(word,six):
    w=word.get('accepted') is True;s=six.get('accepted') is True
    a=word.get('predicted_label','').upper();b=six.get('predicted_label','')
    if six.get('negative') and six.get('confidence',0)>=.8:
        return dict(accepted=False,status='NEGATIVE_OR_MODEL_CONFLICT')
    if w and s and a!=b:
        # A personal specialist can outrank a weaker domain-mismatched hypothesis;
        # confidence scales are uncalibrated, so this is explicitly experimental.
        if six['confidence']>=.9 and word['confidence']<.8:
            return dict(accepted=True,token=b,confidence=six['confidence'],source='six',status='EXPERIMENTAL_SPECIALIST_ROUTE')
        return dict(accepted=False,status='AMBIGUOUS_WORD_COMPONENT')
    if s:return dict(accepted=True,token=b,confidence=six['confidence'],source='six',status='PERSONAL_COMPONENT')
    if w:return dict(accepted=True,token=a,confidence=word['confidence'],source='word40',status='WORD_HYPOTHESIS')
    return dict(accepted=False,status='LOW_CONFIDENCE_OR_UNSUPPORTED')


class Captions:
    def __init__(self):self.tokens=[];self.clear()
    def clear(self):
        self.tokens=[];self.today=False;self.me=False;self.location=False;self.arrival=False;self.college=False
        self.name=None;self.expect_name=False;self.hour=None;self.minute=None;self.period=None;self.numeric=[];self.uncertain=0
    def push(self,token,source,confidence):
        self.tokens.append(dict(token=token,source=source,confidence=confidence));self.tokens=self.tokens[-48:]
        if source=='letters':
            if not self.expect_name or not token or any(c not in LETTERS for c in token):return
            self.name=token;self.expect_name=False;return
        if token=='TODAY':self.today=True
        elif token=='ME':self.me=True
        elif token=='AT_LOCATION':self.location=True
        elif token=='ARRIVE':self.arrival=True
        elif token in ('COLLEGE','NAME'):
            self.college=token=='COLLEGE';self.expect_name=True
        elif token=='TIME':self.numeric=[];self.hour=None;self.minute=None;self.period=None
        elif token in ('EIGHT','THIRTY'):
            value={'EIGHT':8,'THIRTY':30}[token]
            if not self.numeric and 1<=value<=12:self.hour=value;self.numeric=[value]
            elif len(self.numeric)==1 and 0<=value<=59:self.minute=value;self.numeric.append(value)
            else:self.numeric=[];self.hour=None;self.minute=None
        elif token=='MORNING' and len(self.numeric)==2:self.period='AM'
    def snapshot(self):
        clock=f'{self.hour}:{self.minute:02d} {self.period}' if self.hour is not None and self.minute is not None and self.period else None
        clauses=[]
        if self.name and self.location:clauses.append(('I am at ' if self.me else 'At ')+self.name)
        if self.arrival:
            text='Arrival'
            if self.name:text+=' at '+self.name
            if clock:text+=' at '+clock
            clauses.append(text)
        elif clock:clauses.append('Time: '+clock)
        prefix='Today: ' if self.today else ''
        text=prefix+'; '.join(clauses)+'.' if clauses else ''
        if text and self.uncertain:text='[uncertain signs] '+text
        return dict(tokens=list(self.tokens),caption=text,verified_caption='',recognized_name=self.name,recognized_time=clock,
            name_expected=self.expect_name,uncertain_segments=self.uncertain,
            status='UNVERIFIED_COMPOSITION_OF_AUTOMATIC_MODEL_TOKENS',
            limitations='No inferred subject, institution expansion, past tense, missing number, meridiem or dictionary completion. Personalized AT is not verified ASL.')


class Engine:
    def __init__(self,six_folder,five_candidate):
        import auto_asl_webcam as word
        from owner_five_letters import load
        from asl_streaming import Segmenter,SegmentPolicy
        self.word=word;model,self.names,self.scale,config=word.pipeline.load_candidate(word.DEFAULT_CANDIDATE)
        self.model,self.warmup=word.compile_predictor(model)
        self.six,self.six_config=load_six(six_folder);self.five,self.five_config=load(five_candidate,True)
        self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.segmenter=Segmenter(SegmentPolicy())
        self.caption=Captions();self.events=[];self.previous=None;self.previous_t=None;self.letter_decoder=LetterAccumulator()
        self.name_mode=False;self.name_since=None;self.last_letter=None;self.letter_scores=[];self.name_close_ms=1800
        self.dropped_segments=0;self.letters_status='WAITING_FOR_RECOGNIZED_COLLEGE_OR_NAME';self.sequence=0
    def reset(self):
        if self.future is not None:
            self.future.result();self.future=None
        self.segmenter.discard('NEW_TRIAL');self.caption.clear();self.events=[];self.previous=None;self.previous_t=None
        self.letter_decoder=LetterAccumulator();self.name_mode=False;self.last_letter=None;self.letter_scores=[];self.dropped_segments=0
    def infer(self,segment,width,height):
        start=time.perf_counter()
        try:word=self.word.predict_segment(segment,self.model,self.names,self.scale,width,height)
        except Exception as error:word=dict(accepted=False,status='WORD_ERROR',error=str(error))
        try:
            minimal=make_payload([(t,p,ok) for t,(p,ok) in segment['frames']],width,height);value,quality=descriptor(minimal)
            six=six_event(value,self.six)
            if quality['either_hand_rate']<.5:six['accepted']=False
            six['quality']=quality
        except Exception as error:six=dict(accepted=False,status='SIX_ERROR',error=str(error))
        routed=choose(word,six)
        return dict(kind='segment',segment_id=segment['segment_id'],start_ms=segment['start_ms'],end_ms=segment['end_ms'],
            boundary_status=segment['boundary_status'],word=word,six=six,routed=routed,compute_ms=(time.perf_counter()-start)*1000)
    def poll(self,timestamp):
        if self.future is not None and self.future.done():
            event=self.future.result();self.future=None;event['displayed_ms']=timestamp;self.events.append(event)
            route=event['routed']
            if route['accepted']:
                self.caption.push(route['token'],route['source'],route['confidence'])
                if self.caption.expect_name and not self.name_mode:
                    self.name_mode=True;self.name_since=timestamp;self.last_letter=None;self.letter_scores=[];self.letter_decoder=LetterAccumulator()
                    self.segmenter.discard('AUTOMATIC_NAME_ROLE')
            else:self.caption.uncertain+=1
    def observe(self,packed,timestamp,ok,width,height):
        from asl_streaming import motion_observation
        self.poll(timestamp);current=self.word.observation(packed,timestamp,ok,width,height)
        motion=motion_observation(current,self.previous,timestamp-self.previous_t) if self.previous_t is not None else 0.
        self.previous=current;self.previous_t=timestamp
        if self.name_mode:
            side=self.five.side;hand=packed[('left_hand' if side==0 else 'right_hand')+'_landmarks']
            valid=bool(ok and current['hand_geometry_valid'][side] and np.all(hand[:,:2]>=.02) and np.all(hand[:,:2]<=.98))
            p=self.five.predict(current['hand_geometry_xyz'][side].reshape(1,63))[0]
            emitted=self.letter_decoder.update(timestamp,p,valid);self.letters_status=self.letter_decoder.status
            if emitted:self.last_letter=timestamp;self.letter_scores.append(float(p.max()))
            if self.last_letter is not None and timestamp-self.last_letter>=self.name_close_ms:
                text=self.letter_decoder.text()
                if text:
                    score=min(self.letter_scores);self.caption.push(text,'letters',score)
                    self.events.append(dict(kind='name',text=text,confidence=score,start_ms=self.name_since,end_ms=timestamp,accepted=True))
                self.name_mode=False;self.segmenter.discard('NAME_ENDED');self.previous=None;self.previous_t=None
            elif timestamp-self.name_since>15000:
                self.name_mode=False;self.caption.expect_name=False;self.caption.uncertain+=1
                self.events.append(dict(kind='name',accepted=False,status='ABSTAIN_NAME_TIMEOUT',end_ms=timestamp))
            return
        segment=self.segmenter.update(timestamp,(packed,ok),bool(current['hand_geometry_valid'].any()),motion)
        if segment:
            if self.future is None:self.future=self.pool.submit(self.infer,segment,width,height)
            else:
                self.dropped_segments+=1;self.caption.uncertain+=1
                self.events.append(dict(kind='dropped_segment',segment_id=segment['segment_id'],reason='bounded inference worker busy'))
    def finish(self,timestamp):
        if self.future is not None:
            before=time.perf_counter();self.future.result();self.poll(timestamp+round((time.perf_counter()-before)*1000))
        # No artificial rest/EOF name completion. Unreleased content stays explicit.
        return dict(events=list(self.events),caption=self.caption.snapshot(),pending_name=self.name_mode,
            pending_segment=bool(self.segmenter.active),dropped_segments=self.dropped_segments,
            native_letter_buffer=self.letter_decoder.text() if self.name_mode else '',automatic_modes=True)
    def close(self):self.pool.shutdown(wait=True)
