"""V2 bounded-window hypotheses + always-on letters. No prompt input or model edits.

Old release-based engine/exports remain unchanged. V2 timing/routing is experimental.
"""
from collections import deque
import json,time
import numpy as np
from unified_six_engine import Engine,Captions,choose
from quick_six_core import descriptor
from quick_six_webcam import make_payload
from quick_six_mlp import probabilities
from word40_eval_core import sha
from five_letter_core import LetterAccumulator


class StableEvidence:
    def __init__(self):self.candidate=None;self.since=None;self.last=None;self.quiet=None
    def update(self,t,token):
        if token is None:
            self.candidate=None;self.since=None
            if self.quiet is None:self.quiet=t
            if t-self.quiet>=600:self.last=None
            return False
        self.quiet=None
        if self.candidate!=token:self.candidate=token;self.since=t;return False
        if t-self.since>=300 and self.last!=token:self.last=token;return True
        return False


class ClauseCaptions(Captions):
    def __init__(self):super().__init__();self.unassigned_letters=''
    def push(self,token,source,confidence):
        if source=='letter':
            self.tokens.append(dict(token=token,source=source,confidence=confidence));self.tokens=self.tokens[-48:];return
        if source=='letters' and not self.expect_name:
            self.unassigned_letters=token
            self.tokens.append(dict(token=token,source='unassigned_fingerspelling',confidence=confidence));self.tokens=self.tokens[-48:];return
        super().push(token,source,confidence)
        if token=='AT_LOCATION':self.expect_name=True
        if token=='THREE':
            if not self.numeric:self.hour=3;self.numeric=[3]
            elif len(self.numeric)==1:self.minute=3;self.numeric.append(3)
    def snapshot(self):
        value=super().snapshot();value['unassigned_fingerspelling']=getattr(self,'unassigned_letters','');return value


class ClauseEngine(Engine):
    def __init__(self,six_folder,five_candidate,number_model=None):
        super().__init__(six_folder,five_candidate)
        self.caption=ClauseCaptions();self.frames=deque(maxlen=80);self.last_submit=-1;self.latch=StableEvidence()
        self.burst=[];self.burst_scores=[];self.letter_last=None;self.latest_letter=None;self.number_model=None;self.number_classes=None
        self.rolling=True;self.name_close_ms=1200
        self.input_idle=True;self.discard_before=-1
        self.nohands_since=None
        if number_model is not None:
            c=json.loads((number_model/'candidate.json').read_text())
            if sha(number_model/'model.npz')!=c['model_sha256']:raise ValueError('Number-repair model changed')
            with np.load(number_model/'model.npz',allow_pickle=False) as f:self.number_model={k:f[k] for k in f.files}
            self.number_classes=c['classes']
    def reset(self):
        super().reset();self.caption=ClauseCaptions();self.frames.clear();self.last_submit=-1;self.latch=StableEvidence()
        self.burst=[];self.burst_scores=[];self.letter_last=None;self.latest_letter=None
        self.input_idle=True;self.discard_before=-1
        self.nohands_since=None
    def _six(self,frames,w,h):
        value,quality=descriptor(make_payload([(t,p,ok) for t,(p,ok) in frames],w,h))
        if self.number_model is None:
            from quick_six_mlp import event
            r=event(value,self.six)
            if r['predicted_label']=='THIRTY':r.update(accepted=False,status='THREE_COMPETITOR_MISSING')
        else:
            p=probabilities(value,self.number_model)[0];order=np.argsort(-p);i=int(order[0]);c=float(p[i]);margin=float(p[i]-p[order[1]]);name=self.number_classes[i]
            r=dict(predicted_label=name,confidence=c,margin=margin,probabilities=p.tolist(),
                accepted=bool(c>=.6 and margin>=.15 and name not in ('OTHER','IDLE')),negative=bool(c>=.6 and margin>=.15 and name in ('OTHER','IDLE')))
        if quality['either_hand_rate']<.5:r['accepted']=False
        r['quality']=quality;return r
    def infer(self,segment,width,height):
        start=time.perf_counter()
        try:word=self.word.predict_segment(segment,self.model,self.names,self.scale,width,height)
        except Exception as e:word=dict(accepted=False,status='WORD_ERROR',error=str(e))
        try:
            six=self._six(segment['frames'],width,height)
            short=[p for p in segment['frames'] if p[0]>=segment['end_ms']-1000]
            if len(short)>=8:
                other=self._six(short,width,height);six['short_window_label']=other['predicted_label']
                if six['predicted_label']=='THIRTY' and other['predicted_label']=='THREE':six.update(accepted=False,status='THREE_THIRTY_WINDOW_CONFLICT')
        except Exception as e:six=dict(accepted=False,status='SIX_ERROR',error=str(e))
        return dict(kind='segment',segment_id=segment['segment_id'],start_ms=segment['start_ms'],end_ms=segment['end_ms'],
            boundary_status='ROLLING_WINDOW_UNVERIFIED',word=word,six=six,routed=choose(word,six),compute_ms=(time.perf_counter()-start)*1000)
    def poll(self,timestamp):
        if self.future is not None and self.future.done():
            e=self.future.result();self.future=None;e['displayed_ms']=timestamp;r=e['routed']
            if getattr(self,'input_idle',False) or e['start_ms']<=getattr(self,'discard_before',-1):
                self.stale_discarded=getattr(self,'stale_discarded',0)+1
                e['emitted']=False;e['routed']=dict(accepted=False,status='STALE_OR_IDLE_RESULT_DISCARDED');self.events.append(e);return
            token=r.get('token') if r.get('accepted') else None
            # A stable multi-letter burst is a competing stream, never discarded
            # because COLLEGE was missed. Do not assert concurrent word semantics.
            if self.burst and len(self.burst)>=2 and timestamp-self.letter_last<800:
                token=None;e['letter_word_conflict']=True
            e['emitted']=self.latch.update(timestamp,token);self.events.append(e)
            if e['emitted']:self.caption.push(token,r['source'],r['confidence'])
    def observe(self,packed,timestamp,ok,width,height):
        self.observations=getattr(self,'observations',0)+1
        current=self.word.observation(packed,timestamp,ok,width,height)
        if not ok or not np.any(current['hand_geometry_valid']):
            self.idle_observations=getattr(self,'idle_observations',0)+1
            self.input_idle=True;self.discard_before=timestamp;self.frames.clear();self.last_submit=-1
            if hasattr(self,'fspell_ready_until'):self.fspell_ready_until=-1;self.letter_block_until=-1
            if getattr(self,'nohands_since',None) is None:self.nohands_since=timestamp
            self.latch=StableEvidence()
            if not hasattr(self,'letter_decoder'):self.letter_decoder=LetterAccumulator()
            self.letter_decoder.update(timestamp,np.asarray([1.,0.,0.,0.,0.,0.,0.]),False)
            if timestamp-self.nohands_since>=500 and getattr(self,'burst',[]):
                text=''.join(self.burst)
                if len(text)>=2:self.caption.push(text,'letters',min(self.burst_scores))
                self.burst=[];self.burst_scores=[];self.letter_last=None
            self.latest_letter=dict(label='IDLE/NO HANDS',confidence=0.,valid=False,status='IDLE/NO HANDS',compute_ms=0.)
            self.letters_status='IDLE/NO HANDS';self.poll(timestamp);return
        self.input_idle=False;self.nohands_since=None;self.poll(timestamp)
        # Always execute letter inference, independent of word/task cues.
        side=self.five.side;hand=packed[('left_hand' if side==0 else 'right_hand')+'_landmarks']
        valid=bool(ok and current['hand_geometry_valid'][side] and np.all(hand[:,:2]>=.02) and np.all(hand[:,:2]<=.98))
        before=time.perf_counter()
        if valid:self.letter_model_calls=getattr(self,'letter_model_calls',0)+1
        p=self.five.predict(current['hand_geometry_xyz'][side].reshape(1,63))[0] if valid else np.asarray([1.,0.,0.,0.,0.,0.,0.],np.float32)
        emitted=self.letter_decoder.update(timestamp,p,valid);self.letters_status=self.letter_decoder.status
        from five_letter_core import CLASSES
        self.latest_letter=dict(label=CLASSES[int(p.argmax())] if valid else 'NO DOMINANT HAND',confidence=float(p.max()) if valid else 0.,valid=valid,status=self.letters_status,
            compute_ms=(time.perf_counter()-before)*1000)
        if emitted:
            if not self.burst:self.name_since=timestamp
            self.burst.append(emitted);self.burst_scores.append(float(p.max()));self.letter_last=timestamp
            self.caption.push(emitted,'letter',float(p.max()))
            self.events.append(dict(kind='letter',text=emitted,confidence=float(p.max()),start_ms=timestamp,end_ms=timestamp,accepted=True))
        if self.burst and timestamp-self.letter_last>=self.name_close_ms:
            text=''.join(self.burst)
            if len(text)>=2:self.caption.push(text,'letters',min(self.burst_scores))
            self.events.append(dict(kind='name' if self.caption.name==text else 'unassigned_fingerspelling',text=text,
                start_ms=self.name_since,end_ms=timestamp,accepted=len(text)>=2))
            self.burst=[];self.burst_scores=[];self.letter_decoder=LetterAccumulator()
        self.frames.append((timestamp,(packed,ok)))
        while self.frames and timestamp-self.frames[0][0]>1800:self.frames.popleft()
        if len(self.frames)>=8 and timestamp-self.frames[0][0]>=700 and timestamp-self.last_submit>=350 and self.future is None:
            self.sequence+=1;segment=dict(segment_id=self.sequence,start_ms=self.frames[0][0],end_ms=timestamp,
                frames=list(self.frames),boundary_status='ROLLING_WINDOW_UNVERIFIED',caption_allowed=True)
            self.future=self.pool.submit(self.infer,segment,width,height);self.last_submit=timestamp
    def finish(self,timestamp):
        result=super().finish(timestamp);result['pending_name']=bool(self.burst);result['native_letter_buffer']=''.join(self.burst)
        result['always_on_letters']=True;result['timing_policy']=dict(window_ms=1800,stride_min_ms=350,name_completion_ms=1200)
        result['validity_metrics']=dict(observations=getattr(self,'observations',0),idle_observations=getattr(self,'idle_observations',0),
            stale_results_discarded=getattr(self,'stale_discarded',0),letter_model_calls=getattr(self,'letter_model_calls',0))
        return result
