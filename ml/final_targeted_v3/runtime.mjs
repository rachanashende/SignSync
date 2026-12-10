// Dependency-injected MV3/UI/worker example. No camera, storage, prompts or downloads.
// The complete package places this at ml/final_targeted_v3/runtime.mjs.
import * as motion from '../../scripts/motion_contrast_preprocess.mjs';
import * as personal from '../../scripts/quick_six_preprocess.mjs';
import {sequenceGeometry} from '../../scripts/component_motion_preprocess.mjs';
import * as HandModule from '../../scripts/five_hand_preprocess.js';
import {TaskGate,routeTargeted} from '../../scripts/recognition_task_gate.mjs';
import {compose} from '../../scripts/compositional_captions.mjs';
import {preprocess as wordFeatures} from './word471_preprocess.mjs';
const hand=HandModule.default||globalThis.FiveHandPreprocess;
const LETTERS=['<blank>','<other>','B','M','S','I','T'];
const PROTECTED=['TODAY','ME','ARRIVE','THREE','THIRTY','AT_LOCATION'];
const FOCUS=['MORNING','EIGHT','THIRTY','ARRIVE','AT_LOCATION','COLLEGE','OTHER','IDLE','THREE','TODAY','ME'];
const OVERLAY=['B','M','S','I','T','THREE','THIRTY','AT_LOCATION','OTHER','IDLE','TODAY','ME','ARRIVE','EIGHT','MORNING','COLLEGE'];
const flags=p=>p.map((_,i)=>i);

export function frameFromLandmarks({leftHand=null,rightHand=null,pose=null,inferenceOk=true},timestampMs){
 if(!Number.isSafeInteger(timestampMs)||timestampMs<0)throw Error('Native increasing VIDEO timestamp required');
 const points=(a,n)=>{if(a===null)return Array.from({length:n},()=>[0,0,0]);if(a.length!==n)throw Error('Wrong landmark count');return a.map(p=>{const q=Array.isArray(p)?p:[p.x,p.y,p.z];if(q.length!==3||q.some(v=>!Number.isFinite(v)))throw Error('Nonfinite landmark');return q.map(Math.fround);});};
 if(typeof inferenceOk!=='boolean'||(!inferenceOk&&(leftHand||rightHand||pose)))throw Error('Failed inference must have missing groups');
 // Only eight body joints are used; zero unused pose positions (including face).
 const body=points(pose,33).map((p,i)=>[11,12,13,14,15,16,23,24].includes(i)?p:[0,0,0]);
 return {timestamp_ms:timestampMs,inference_ok:inferenceOk,left_hand_present:leftHand!==null,right_hand_present:rightHand!==null,pose_present:pose!==null,
  left_hand_landmarks:points(leftHand,21),right_hand_landmarks:points(rightHand,21),pose_landmarks:body};
}
function bounds(points){return points.every(p=>p[0]>=.02&&p[0]<=.98&&p[1]>=.02&&p[1]<=.98);}
function framing(f){return f.inference_ok&&f.pose_present&&bounds([f.pose_landmarks[11],f.pose_landmarks[12]])&&(f.left_hand_present||f.right_hand_present)&&(!f.left_hand_present||bounds(f.left_hand_landmarks))&&(!f.right_hand_present||bounds(f.right_hand_landmarks));}
function top(p,labels,threshold=.6,margin=.15){
 if(p.length!==labels.length||p.some(v=>!Number.isFinite(v)||v<0)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>1e-4)throw Error('Invalid softmax output/label mapping');
 const order=flags(p).sort((a,b)=>p[b]-p[a]),i=order[0],name=labels[i],m=p[i]-p[order[1]],negative=['OTHER','IDLE'].includes(name);
 return {predicted_label:name,confidence:p[i],margin:m,accepted:p[i]>=threshold&&m>=margin&&!negative,negative:p[i]>=threshold&&m>=margin&&negative,probabilities:p};
}
export function blendTM(base,pair){
 if(base.length!==7||pair.length!==3)throw Error('7-base/3-pair outputs required');
 const out=base.slice(),i=base.indexOf(Math.max(...base));if([3,6].includes(i)){const mass=Math.fround(base[3]+base[6]);out[3]=Math.fround(mass*pair[0]);out[6]=Math.fround(mass*pair[1]);out[1]=Math.fround(out[1]+Math.fround(mass*pair[2]));}return out;
}
function supportedFallback(word,six){
 const label=(word.predicted_label||'').toUpperCase();
 if(word.accepted&&!FOCUS.includes(label)){if(six.accepted)return {accepted:false,status:'OUT_OF_SCOPE_POSITIVE_CONFLICT'};return {accepted:true,token:label,confidence:word.confidence,source:'word40',status:'WORD_OUTSIDE_PERSONAL_VOCABULARY'};}
 if(six.negative&&six.confidence>=.8)return {accepted:false,status:'NEGATIVE_OR_MODEL_CONFLICT'};
 if(word.accepted&&six.accepted&&label!==six.predicted_label){if(six.confidence>=.9&&word.confidence<.8)return {accepted:true,token:six.predicted_label,confidence:six.confidence,source:'six',status:'EXPERIMENTAL_SPECIALIST_ROUTE'};return {accepted:false,status:'AMBIGUOUS_WORD_COMPONENT'};}
 if(six.accepted)return {accepted:true,token:six.predicted_label,confidence:six.confidence,source:'six',status:'PERSONAL_COMPONENT'};
 if(word.accepted)return {accepted:true,token:label,confidence:word.confidence,source:'word40',status:'WORD_HYPOTHESIS'};
 return {accepted:false,status:'LOW_CONFIDENCE_OR_UNSUPPORTED'};
}
export class FinalV3Runtime{
 constructor(tf,lanes,onUpdate=()=>{}){this.tf=tf;this.lanes=lanes;this.onUpdate=onUpdate;this.epoch=0;this.busy=false;this.previous=-1;this.reset();}
 reset(){this.epoch++;this.gate=new TaskGate();this.frames=[];this.tokens=[];this.decoder=new hand.LetterAccumulator();this.burst='';this.burstConfidence=[];this.lastSubmit=-1;this.lastSample=-1;this.dimensions=null;this.stable=null;this.stableSince=null;this.lastWord=null;this.quietSince=null;this.previous=-1;this.update('CLEARED');}
 update(status,raw=null){const result={status,raw,tokens:[...this.tokens],...compose(this.tokens)};this.onUpdate(result);return result;}
 push(token,source,confidence){this.tokens.push({token,source,confidence});this.tokens=this.tokens.slice(-48);}
 finishLetters(){if(this.burst.length>=2)this.push(this.burst,'letters',Math.min(...this.burstConfidence));this.burst='';this.burstConfidence=[];this.gate.spelling=false;}
 async scores(lane,input,shape){
  if(!lane?.model)throw Error('Explicit authorized model lane unavailable');const x=this.tf.tensor(input,shape,'float32');let y;
  try{y=lane.kind==='graph'?await lane.model.executeAsync({landmarks:x},'Identity:0'):lane.model.predict(x);if(Array.isArray(y)){if(y.length!==1)throw Error('Unexpected multiple outputs');y=y[0];}return Array.from(await y.data());}finally{x.dispose();if(Array.isArray(y))y.forEach(t=>t.dispose());else y?.dispose();}
 }
 async window(frames,w,h){
  const o=this.lanes.overlay,d=motion.descriptor(frames,w,h),p=await this.scores(o,motion.normalize(d,o.normalization),[1,1959]);
  const c=motion.decide(p,d,o.decision,motion.coverage(frames,w,h),motion.circleTurn(frames,w,h));
  let fallback={accepted:false,status:'UNAVAILABLE_FALLBACK'};
  if(!c.accepted||['OTHER','IDLE'].includes(c.predicted_label)){
   const lane=this.lanes.personal,d1375=personal.descriptor(frames,w,h);let six=top(await this.scores(lane,personal.normalize(d1375,lane.normalization),[1,1375]),lane.labels);
   const short=frames.filter(f=>f.timestamp_ms>=frames.at(-1).timestamp_ms-1000);
   if(short.length>=8){const s=top(await this.scores(lane,personal.normalize(personal.descriptor(short,w,h),lane.normalization),[1,1375]),lane.labels);if(six.predicted_label==='THIRTY'&&s.predicted_label==='THREE')six.accepted=false;}
   if(motion.coverage(frames,w,h)<.5)six.accepted=false;
   if(PROTECTED.includes(six.predicted_label))six.accepted=false;
   if(six.accepted)fallback={accepted:true,token:six.predicted_label,confidence:six.confidence,source:'six',status:'UNCHANGED_WORKING_COMPONENT'};
   else{
    const word=this.lanes.word,out=wordFeatures(frames,w,h,word.scale.values||word.scale),q=await this.scores(word,out.features,[1,60,471]);let e=top(q,word.labels);
    const coverage=frames.filter(framing).length/frames.length;if(motion.coverage(frames,w,h)<.5||coverage<.5)e.accepted=false;
    if(['TODAY','ME','ARRIVE'].includes(e.predicted_label.toUpperCase()))e.accepted=false;
    fallback=supportedFallback(e,six);
   }
  }
  return {start_ms:frames[0].timestamp_ms,end_ms:frames.at(-1).timestamp_ms,contrast:c,routed:routeTargeted(c,fallback,this.gate.spelling)};
 }
 accept(e,now){const r=this.gate.worker(e);if(e.start_ms<=this.gate.cutoff||this.gate.idle)return this.update(r.status,e);
  const token=r.accepted?r.token:null;
  if(token===null){this.stable=null;this.stableSince=null;if(this.quietSince===null)this.quietSince=now;if(now-this.quietSince>=600)this.lastWord=null;}
  else{this.quietSince=null;if(this.stable!==token){this.stable=token;this.stableSince=now;}else if(now-this.stableSince>=300&&this.lastWord!==token){this.push(token,r.source,r.confidence);this.lastWord=token;}}
  return this.update(r.status,e);
 }
 async observe(frame,width,height){
  if(this.observing)return this.update('FRAME_DROPPED_BUSY');this.observing=true;
  try{return await this.observeSerial(frame,width,height);}finally{this.observing=false;}
 }
 async observeSerial(frame,width,height){
  const t=frame.timestamp_ms;if(!Number.isSafeInteger(t)||t<=this.previous)throw Error('Strictly increasing native timestamps required');this.previous=t;
  if(this.dimensions&&(width!==this.dimensions[0]||height!==this.dimensions[1]))throw Error('Source dimensions changed; reset explicitly before continuing');this.dimensions=[width,height];
  const epoch=this.epoch,{rows}=sequenceGeometry([frame],width,height),geometry=rows[0],valid=frame.inference_ok&&geometry.gv.some(Boolean),state=this.gate.hand(t,valid);
  if(!valid){this.frames=[];this.stable=null;this.stableSince=null;this.lastWord=null;this.quietSince=t;
   this.decoder.update(t,[1,0,0,0,0,0,0],false);if(this.gate.absentSince!==null&&t-this.gate.absentSince>=500)this.finishLetters();return this.update('IDLE/NO HANDS');}
  if(this.lastSample>=0&&t-this.lastSample<1000/15)return this.update('SAMPLED_OUT');this.lastSample=t;
  if(this.burst)this.gate.spelling=true;
  const right=frame.right_hand_landmarks,rightValid=frame.right_hand_present&&geometry.gv[1]&&bounds(right);
  let p=[1,0,0,0,0,0,0];
  if(rightValid&&this.gate.allowLetter(t)){
   const base=this.lanes.letters,pair=this.lanes.pair,a=hand.preprocess(right,width,height,base.normalization),b=hand.fromGeometry(a.geometry,pair.normalization).map(v=>Math.max(-5,Math.min(5,v)));
   const bp=await this.scores(base,a.features,[1,288]),pp=await this.scores(pair,b,[1,288]);if(epoch!==this.epoch||this.gate.idle)return this.update('STALE_LETTER_RESULT_DISCARDED');p=blendTM(bp,pp);
  }
  const added=this.decoder.update(t,p,rightValid);
  if(added){this.gate.committedLetter();this.burst+=added;this.burstConfidence.push(Math.max(...p));this.push(added,'letter',Math.max(...p));}
  if(this.decoder.release!==null&&rightValid&&t-this.decoder.release>=250&&this.burst)this.finishLetters();
  this.frames.push(frame);this.frames=this.frames.filter(f=>t-f.timestamp_ms<=1800).slice(-80);
  if(this.frames.length>=8&&t-this.frames[0].timestamp_ms>=700&&t-this.lastSubmit>=350&&!this.busy){
   this.busy=true;this.lastSubmit=t;const captured=[...this.frames];
   this.window(captured,width,height).then(e=>{if(epoch===this.epoch)this.accept(e,this.previous);}).catch(error=>{if(epoch===this.epoch)this.update('INFERENCE_ERROR',{error:String(error)});}).finally(()=>{this.busy=false;});
  }
  return this.update('TRACKING',{letter:LETTERS[p.indexOf(Math.max(...p))],confidence:Math.max(...p),rightValid});
 }
}
export async function loadFinalV3(tf,assets,onUpdate){
 const expected={word:40,personal:11,overlay:16,letters:7,pair:3},inputs={word:471,personal:1375,overlay:1959,letters:288,pair:288},lanes={};
 const json=async url=>{const r=await fetch(url);if(!r.ok)throw Error('Missing explicit asset '+url);return r.json();};
 for(const name of Object.keys(expected))if(!assets[name]?.authorizedForThisUse)throw Error(name+': redistribution/use clearance unresolved or asset not configured');
 for(const name of Object.keys(expected)){
  const a=assets[name];if(!a?.authorizedForThisUse)throw Error(name+': redistribution/use clearance unresolved or asset not configured');
  const labels=(await json(a.labelsUrl)).index_to_class;if(labels.length!==expected[name])throw Error('Wrong '+name+' label count');
  const expectedOrder=name==='personal'?FOCUS:name==='overlay'?OVERLAY:name==='letters'?LETTERS:name==='pair'?['M','T','OTHER']:null;
  if(expectedOrder&&JSON.stringify(labels)!==JSON.stringify(expectedOrder))throw Error('Wrong '+name+' label ORDER');
  const model=name==='word'?await tf.loadGraphModel(a.modelUrl):await tf.loadLayersModel(a.modelUrl);
  if(name!=='word'&&(model.inputs[0].shape[1]!==inputs[name]||model.outputs[0].shape[1]!==expected[name]))throw Error('Wrong '+name+' model interface');
  lanes[name]={model,labels,kind:name==='word'?'graph':'layers',normalization:a.normalizationUrl?await json(a.normalizationUrl):null,
   scale:a.scaleUrl?await json(a.scaleUrl):null,decision:a.decisionUrl?await json(a.decisionUrl):null};
 }
 if(JSON.stringify(lanes.word.labels)!==JSON.stringify(assets.expectedWordLabels))throw Error('Compare exact pinned40 word order');
 return new FinalV3Runtime(tf,lanes,onUpdate);
}
