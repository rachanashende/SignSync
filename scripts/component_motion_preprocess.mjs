// Personal component contract ONLY: motion-enabled 60x471, separate TRAIN RMS.
// No camera, labels, expected signs, sentence templates or learned parameters.
import {slots} from '../handoff/experimental_stream_v1/run_20261206_v1/preprocess.mjs';
export const VERSION='PERSONAL_SENTENCE_COMPONENTS_471_v1_EXPERIMENTAL';
const f=Math.fround,POSE=[11,12,13,14,15,16,23,24];
function points(frame,group,n){
 const a=frame[group+'_landmarks'],present=frame[group+'_present'];
 if(typeof present!=='boolean'||(present&&!frame.inference_ok)||!Array.isArray(a)||a.length!==n)throw Error('Invalid source shape/mask');
 return a.map(p=>{if(!Array.isArray(p)||p.length!==3||p.some(v=>!Number.isFinite(f(v))||(!present&&v!==0)))throw Error('Invalid coordinates');return p.map(f);});
}
function geometry(frame,width,height){
 if(typeof frame.inference_ok!=='boolean')throw Error('Boolean inference mask required');
 const hands=[points(frame,'left_hand',21),points(frame,'right_hand',21)],pose=points(frame,'pose',33);
 for(const group of [...hands,pose])for(const p of group)p[1]*=height/width;
 const detected=[frame.left_hand_present,frame.right_hand_present],pd=frame.pose_present;
 const origin=[(pose[11][0]+pose[12][0])/2,(pose[11][1]+pose[12][1])/2];
 const span=Math.hypot(pose[11][0]-pose[12][0],pose[11][1]-pose[12][1]);
 const body=frame.inference_ok&&pd&&span>1e-4,values=new Float32Array(454),valid=new Uint8Array(454);
 const gv=[],bv=[],sv=[];
 for(let h=0;h<2;h++){
  const local=hands[h].map(p=>p.map((v,k)=>v-hands[h][0][k]));
  const palm=Math.sqrt([5,9,13,17].reduce((s,i)=>s+local[i][0]**2+local[i][1]**2,0)/4);
  gv[h]=detected[h]&&palm>1e-4;bv[h]=detected[h]&&body;sv[h]=gv[h]&&bv[h];
  for(let j=0;j<21;j++){
   for(let k=0;k<3;k++)if(gv[h]){let i=h*63+j*3+k;values[i]=f(local[j][k]/palm);valid[i]=1;}
   for(let k=0;k<2;k++)if(bv[h]){let i=126+h*42+j*2+k;values[i]=f((hands[h][j][k]-origin[k])/span);valid[i]=1;}
  }
  if(sv[h]){values[226+h]=f(palm/span);valid[226+h]=1;}
 }
 if(body)for(let j=0;j<8;j++)for(let k=0;k<2;k++){let i=210+j*2+k;values[i]=f((pose[POSE[j]][k]-origin[k])/span);valid[i]=1;}
 if([...values].some(v=>!Number.isFinite(v)))throw Error('Derived coordinate overflow');
 const flags=[...detected,pd,frame.inference_ok,...gv,...bv,body,...sv,0,0,0,0,0].map(Number);
 return {values,valid,flags,gv,bv,body};
}
export function sequenceGeometry(frames,width,height){
 if(!Array.isArray(frames)||frames.length<1||frames.length>3000)throw Error('Invalid frame count');
 if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0||width>16384||height>16384)throw Error('Invalid dimensions');
 const selected=slots(frames.map(r=>r.timestamp_ms)),rows=frames.map(r=>geometry(r,width,height));
 const blocks=[[0,63,228,0,11],[63,126,291,1,12],[126,168,354,0,13],[168,210,396,1,14],[210,226,438,0,15]];
 for(let t=1;t<rows.length;t++){
  const dt=(frames[t].timestamp_ms-frames[t-1].timestamp_ms)/1000;if(!(dt>0&&dt<=.25))continue;
  for(let b=0;b<blocks.length;b++){
   const [start,end,dest,side,flag]=blocks[b],a=rows[t-1],r=rows[t];
   const okay=b<2?(r.gv[side]&&a.gv[side]):b<4?(r.bv[side]&&a.bv[side]):r.body&&a.body;
   if(!okay)continue;r.flags[flag]=1;
   for(let i=start;i<end;i++){const j=dest+i-start;r.values[j]=f((r.values[i]-a.values[i])/dt);r.valid[j]=1;}
  }
 }
 return {rows,slots:selected};
}
export function preprocess(frames,width,height,scale){
 if(!Array.isArray(scale)||scale.length!==454||scale.some(v=>!Number.isFinite(f(v))||f(v)<=0))throw Error('Invalid TRAIN scale');
 const {rows,slots:selected}=sequenceGeometry(frames,width,height);
 const packed=rows.map(r=>{
  const result=new Float32Array(471);
  for(let i=0;i<454;i++)if(r.valid[i])result[i]=Math.max(-20,Math.min(20,f(r.values[i]/f(scale[i]))));
  result.set(r.flags,454);result[470]=1;
  if([...result].some(v=>!Number.isFinite(v)))throw Error('Nonfinite packed features');return result;
 });
 const features=new Float32Array(60*471);selected.forEach((s,i)=>{if(s>=0)features.set(packed[s],i*471);});
 return {features,slots:selected,shape:[60,471],dtype:'float32'};
}
