// Experimental geometry-only contract. Not compatible with December 4's 149 inputs.
// Pure numerical code: no camera, network, labels, model or sentence templates.
export const VERSION = 'ASL_GEOMETRY_STATIC_471_STREAM_v1_EXPERIMENTAL';
const POSE = [11,12,13,14,15,16,23,24];
const f = Math.fround;
const zeros = n => Array(n).fill(0);

export function slots(times) {
  if (!Array.isArray(times) || !times.length || times.some((t,i) => !Number.isSafeInteger(t) || t < 0 || (i && t <= times[i-1])) || times.at(-1) > Math.floor(Number.MAX_SAFE_INTEGER/59)) throw Error('Invalid timestamps');
  if (times.length < 60) return [...times.map((_,i)=>i), ...Array(60-times.length).fill(-1)];
  return Array.from({length:60},(_,i)=>{
    const target=59*times[0]+i*(times.at(-1)-times[0]); let best=0, distance=Infinity;
    for (let j=0;j<times.length;j++) { const d=Math.abs(59*times[j]-target); if(d<distance){best=j;distance=d;} }
    return best;
  });
}

function points(frame,group,n) {
  const a=frame[group+'_landmarks'], present=frame[group+'_present'];
  if(typeof present!=='boolean' || (present && !frame.inference_ok) || !Array.isArray(a) || a.length!==n)throw Error('Invalid mask/shape');
  return a.map(p=>{
    if(!Array.isArray(p) || p.length!==3 || p.some(v=>!Number.isFinite(v) || (!present && v!==0)))throw Error('Invalid coordinates/missingness');
    const result=p.map(f);if(result.some(v=>!Number.isFinite(v)))throw Error('Float32 overflow');return result;
  });
}

export function frameFeatures(frame,width,height,scale) {
  if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0||width>16384||height>16384 || !Array.isArray(scale)||scale.length!==454||scale.some(x=>!Number.isFinite(f(x))||f(x)<=0) || typeof frame.inference_ok!=='boolean')throw Error('Invalid dimensions/scale/inference');
  const hands=[points(frame,'left_hand',21),points(frame,'right_hand',21)], pose=points(frame,'pose',33);
  for(const group of [...hands,pose])for(const p of group)p[1]*=height/width;
  const detected=[frame.left_hand_present,frame.right_hand_present], pd=frame.pose_present;
  const origin=[(pose[11][0]+pose[12][0])/2,(pose[11][1]+pose[12][1])/2];
  const bodyScale=Math.hypot(pose[11][0]-pose[12][0],pose[11][1]-pose[12][1]);
  const body=frame.inference_ok && pd && bodyScale>1e-4;
  const values=zeros(454), gv=[], bv=[], sv=[];
  for(let h=0;h<2;h++) {
    const local=hands[h].map(p=>p.map((v,k)=>v-hands[h][0][k]));
    const palm=Math.sqrt([5,9,13,17].reduce((s,i)=>s+local[i][0]**2+local[i][1]**2,0)/4);
    gv[h]=detected[h] && palm>1e-4; bv[h]=detected[h] && body; sv[h]=gv[h] && bv[h];
    for(let j=0;j<21;j++) {
      for(let k=0;k<3;k++)if(gv[h])values[h*63+j*3+k]=f(local[j][k]/palm);
      for(let k=0;k<2;k++)if(bv[h])values[126+h*42+j*2+k]=f((hands[h][j][k]-origin[k])/bodyScale);
    }
    if(sv[h])values[226+h]=f(palm/bodyScale);
  }
  if(body)for(let j=0;j<8;j++)for(let k=0;k<2;k++)values[210+j*2+k]=f((pose[POSE[j]][k]-origin[k])/bodyScale);
  if(values.some(v=>!Number.isFinite(v)))throw Error('Nonfinite derived coordinates');
  const out=new Float32Array(471);
  for(let i=0;i<228;i++)out[i]=Math.max(-20,Math.min(20,f(values[i]/f(scale[i]))));
  out.set([...detected,pd,frame.inference_ok,...gv,...bv,body,...sv].map(Number),454);
  out[470]=1; return out;
}

export function preprocess(frames,width,height,scale) {
  if(!Array.isArray(frames)||frames.length<1||frames.length>3000)throw Error('Invalid frame budget');
  const selected=slots(frames.map(r=>r.timestamp_ms));
  const packed=frames.map(r=>frameFeatures(r,width,height,scale));
  const result=new Float32Array(60*471);
  selected.forEach((source,i)=>{if(source>=0)result.set(packed[source],i*471);});
  return {features:result,slots:selected,shape:[60,471],dtype:'float32'};
}

export class CaptionStream {
  constructor(){this.tokens=[];this.seen=[];}
  push(e){
    const key=JSON.stringify([e.stream,e.segment_id]);if(this.seen.includes(key))return false;
    this.seen.push(key);this.seen=this.seen.slice(-256);
    if(!e.accepted || !['word','fingerspelling'].includes(e.stream) || !e.text?.trim())return false;
    this.tokens.push(e.text.trim());this.tokens=this.tokens.slice(-32);return true;
  }
  text(){return this.tokens.join(' ');}
}

export class CTCAccumulator {
  constructor(characters,blank=0){this.characters=characters;this.blank=blank;this.lastId=blank;this.lastTime=-1;this.output='';}
  append(time,id){
    if(time<this.lastTime)throw Error('Nonmonotonic CTC frame');if(time===this.lastTime)return '';
    this.lastTime=time;let added='';
    if(id!==this.blank && id!==this.lastId){added=this.characters[id]??'\ufffd';this.output+=added;}
    this.lastId=id;return added;
  }
}
