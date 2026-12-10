// Live task/idle state ONLY; model predictions and stable letter decoder are external.
// No vocabulary completion, prompts or expected names/times.
export function routeTargeted(contrast,fallback,spelling=false){
 if(contrast.accepted&&!['OTHER','IDLE'].includes(contrast.predicted_label)){
  if(['B','M','S','I','T'].includes(contrast.predicted_label))return {accepted:false,status:'STATIC_LETTER_EVIDENCE'};
  if(spelling)return {accepted:false,status:'ACTIVE_FINGERSPELLING_CONFLICT'};
  return {accepted:true,token:contrast.predicted_label,confidence:contrast.confidence,source:'targeted_overlay',status:'PERSONAL_TARGETED_EVIDENCE'};
 }
 if(spelling&&fallback?.accepted)return {accepted:false,status:'ACTIVE_FINGERSPELLING_CONFLICT'};
 if(fallback?.accepted&&['TODAY','ME','ARRIVE','THREE','THIRTY','AT_LOCATION'].includes(fallback.token))return {accepted:false,status:'TARGETED_AGREEMENT_REQUIRED'};
 return fallback||{accepted:false,status:'LOW_CONFIDENCE_OR_UNSUPPORTED'};
}
export class TaskGate{
 constructor(){this.idle=true;this.cutoff=-1;this.readyUntil=-1;this.blockUntil=-1;this.spelling=false;this.absentSince=null;}
 hand(t,valid){
  if(!Number.isInteger(t)||t<0)throw Error('Native integer timestamp required');
  if(typeof valid!=='boolean')throw Error('Explicit geometry-valid hand mask required');
  if(!valid){this.idle=true;this.cutoff=t;this.readyUntil=-1;this.blockUntil=-1;if(this.absentSince===null)this.absentSince=t;if(t-this.absentSince>=500)this.spelling=false;return {status:'IDLE/NO HANDS',clearRawBuffers:true,suppressAllPredictions:true,preserveCompletedCaption:true};}
  this.idle=false;this.absentSince=null;return {status:'TRACKING',clearRawBuffers:false,suppressAllPredictions:false};
 }
 worker(e){
  if(this.idle||e.start_ms<=this.cutoff)return {accepted:false,status:'STALE_OR_IDLE_RESULT_DISCARDED'};
  const c=e.contrast||{};
  if(c.accepted){if(['B','M','S','I','T'].includes(c.predicted_label))this.readyUntil=e.end_ms+700;
   else if(!this.spelling){this.blockUntil=e.end_ms+350;this.readyUntil=-1;}}
  if(this.spelling&&e.routed?.accepted)return {accepted:false,status:'ACTIVE_FINGERSPELLING_CONFLICT'};
  return e.routed;
 }
 allowLetter(t){return !this.idle&&(this.spelling||(t>this.blockUntil&&t<=this.readyUntil));}
 committedLetter(){if(!this.idle)this.spelling=true;}
 observedOtherRelease(durationMs){if(durationMs>=250)this.spelling=false;}
}
