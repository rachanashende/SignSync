// New personal1959 contract only; no expected labels, names or sentence inputs.
import {descriptor as originalDescriptor} from './quick_six_preprocess.mjs';
import {sequenceGeometry} from './component_motion_preprocess.mjs';
const f=Math.fround;
function shape(g){
 const p=Array.from({length:21},(_,i)=>Array.from(g.slice(i*3,i*3+3))),v=Array.from(g);
 const sub=(a,b)=>a.map((x,i)=>f(x-b[i]));
 const dot=(a,b)=>f(f(f(a[0]*b[0])+f(a[1]*b[1]))+f(a[2]*b[2]));
 const norm=a=>f(Math.sqrt(dot(a,a)));
 for(let i=0;i<21;i++)for(let j=i+1;j<21;j++)v.push(norm(sub(p[i],p[j])));
 for(const finger of [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]])for(let j=1;j<4;j++){
  const u=sub(p[finger[j-1]],p[finger[j]]),w=sub(p[finger[j+1]],p[finger[j]]);v.push(f(dot(u,w)/Math.max(f(norm(u)*norm(w)),1e-6)));
 }return v;
}
function mean(a){let s=0;for(const x of a)s=f(s+x);return f(s/a.length);}
function quantile(a,q){if(!a.length)return 0;const b=[...a].sort((x,y)=>x-y),i=(b.length-1)*q,l=Math.floor(i);return b[l]+(b[Math.ceil(i)]-b[l])*(i-l);}
function norm(a){return f(Math.sqrt(a.reduce((s,v)=>f(s+f(v*v)),0)));}
export function descriptor(frames,width,height){
 const base=originalDescriptor(frames,width,height),{rows}=sequenceGeometry(frames,width,height),shapes=[];
 const speed=[],orientation=[],wrist=[];let adjacent=0,badjacent=0;
 for(const r of rows)if(r.gv[1])shapes.push(shape(r.values.slice(63,126)));
 if(!shapes.length)shapes.push(Array(288).fill(0));
 const means=[],std=[];
 for(let j=0;j<288;j++){const a=shapes.map(r=>r[j]),m=mean(a);means.push(m);std.push(f(Math.sqrt(mean(a.map(v=>f(f(v-m)**2))))));}
 for(let i=1;i<rows.length;i++){
  const dt=(frames[i].timestamp_ms-frames[i-1].timestamp_ms)/1000,a=rows[i-1],b=rows[i];if(!(dt>0&&dt<=.25))continue;
  if(a.gv[1]&&b.gv[1]){
   adjacent++;const ga=a.values.slice(63,126),gb=b.values.slice(63,126),dist=[];
   for(let j=0;j<21;j++)dist.push(norm([0,1,2].map(k=>f(gb[j*3+k]-ga[j*3+k]))));
   speed.push(mean(dist)/dt);
   const va=Array.from(ga.slice(27,30)),vb=Array.from(gb.slice(27,30)),na=Math.max(norm(va),1e-6),nb=Math.max(norm(vb),1e-6);
   orientation.push(norm(va.map((v,k)=>f(f(v/na)-f(vb[k]/nb))))/dt);
  }
  if(a.bv[1]&&b.bv[1]){badjacent++;wrist.push(norm([f(b.values[168]-a.values[168]),f(b.values[169]-a.values[169])])/dt);}
 }
 const motion=[quantile(speed,.5),quantile(speed,.9),quantile(orientation,.5),quantile(orientation,.9),quantile(wrist,.5),quantile(wrist,.9),adjacent/(rows.length-1),badjacent/(rows.length-1)];
 return Float32Array.from([...base,...means,...std,...motion]);
}
export function normalize(value,stats){
 if(value.length!==1959||stats.mean.length!==1959||stats.std.length!==1959||stats.std.some(v=>!(v>0)))throw Error('Contrast1959 normalization mismatch');
 return Float32Array.from(value,(v,i)=>Math.max(-5,Math.min(5,f(f(v-stats.mean[i])/stats.std[i]))));
}
export function route(base,c){
 if(c.accepted){const label=c.predicted_label;
  if(['OTHER','IDLE'].includes(label)&&base.accepted&&!['THREE','THIRTY','AT_LOCATION'].includes(base.token))return base;
  if(['B','M','S','I','T','OTHER','IDLE'].includes(label))return {accepted:false,status:'LETTER_OR_NEGATIVE_CONTRAST',contrast_label:label};
  if(base.accepted&&base.token!==label)return {accepted:false,status:'CONTRAST_COMPONENT_CONFLICT'};
  return {accepted:true,token:label,source:'motion_contrast',confidence:c.confidence,status:'PERSONAL_MOTION_CONTRAST'};
 }
 if(['THIRTY','AT_LOCATION','THREE'].includes(base.token))return {accepted:false,status:'CONTRAST_REQUIRED_FOR_COMPETING_COMPONENT'};
 return base;
}
export function coverage(frames,width,height){const {rows}=sequenceGeometry(frames,width,height);return rows.filter(r=>r.gv[0]||r.gv[1]).length/rows.length;}
export function circleTurn(frames,width,height){
 const {rows}=sequenceGeometry(frames,width,height),d=[],good=[];
 for(let i=1;i<rows.length;i++){const a=rows[i-1],b=rows[i],v=[f(b.values[168]-a.values[168]),f(b.values[169]-a.values[169])];d.push(v);good.push(a.bv[1]&&b.bv[1]&&frames[i].timestamp_ms-frames[i-1].timestamp_ms<=250&&norm(v)>.002);}
 let turn=0;for(let i=1;i<d.length;i++)if(good[i]&&good[i-1])turn+=Math.atan2(f(f(d[i-1][0]*d[i][1])-f(d[i-1][1]*d[i][0])),f(f(d[i-1][0]*d[i][0])+f(d[i-1][1]*d[i][1])));return Math.abs(turn);
}
export function decide(probabilities,value,config,eitherHandRate,turn=null){
 if(!Number.isFinite(eitherHandRate)||eitherHandRate<0||eitherHandRate>1)throw Error('Explicit either-hand coverage required');
 const order=probabilities.map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]),i=order[0][1],label=config.classes[i],motion=Array.from(value.slice(-8));
 let accepted=probabilities[i]>=.8&&probabilities[i]-order[1][0]>=.25&&(eitherHandRate>=.5||label==='IDLE');
 let gate=true;if(['THIRTY','AT_LOCATION'].includes(label)){const floor=config.motion_floors[label];
  if(config.strict_motion){if(label==='AT_LOCATION'&&!Number.isFinite(turn))throw Error('Circular-motion evidence required');gate=label==='THIRTY'?motion[1]>=floor[0]:motion[3]>=floor[1]&&motion[5]>=floor[2]&&turn>=config.circle_floor;}
  else gate=motion[1]>=floor[0]||motion[3]>=floor[1]||motion[5]>=floor[2];accepted=accepted&&gate;}
 return {predicted_label:label,confidence:probabilities[i],margin:probabilities[i]-order[1][0],accepted,motion,motion_gate_passed:gate};
}
