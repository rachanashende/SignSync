// 1375 sequence statistics for the NEW personal six-sign MLP, not old word inputs.
import {sequenceGeometry} from './component_motion_preprocess.mjs';
const f=Math.fround;
export function descriptor(frames,width,height){
 if(frames.length<8||frames.at(-1).timestamp_ms-frames[0].timestamp_ms<500)throw Error('Insufficient real observations');
 const {rows}=sequenceGeometry(frames,width,height),n=rows.length,start=frames[0].timestamp_ms,duration=frames.at(-1).timestamp_ms-start;
 const result=new Float32Array(1375),bins=[[],[],[],[]];
 for(let i=0;i<n;i++)bins[Math.min(Math.floor((frames[i].timestamp_ms-start)*4/(duration+1)),3)].push(i);
 let offset=0;
 for(const ids of bins){
  for(let j=0;j<228;j++){
   let sum=0;for(const i of ids)sum=f(sum+rows[i].values[j]);result[offset+j]=ids.length?f(sum/ids.length):0;
  }offset+=228;
 }
 for(let j=0;j<228;j++){
  let mean=0;for(const r of rows)mean=f(mean+r.values[j]);mean=f(mean/n);
  let variance=0;for(const r of rows){const delta=f(r.values[j]-mean);variance=f(variance+f(delta*delta));}
  result[offset+j]=f(Math.sqrt(f(variance/n)));
 }offset+=228;
 for(let j=228;j<454;j++){let sum=0;for(const r of rows)sum=f(sum+Math.abs(r.values[j]));result[offset+j-228]=f(sum/n);}offset+=226;
 for(let j=0;j<9;j++){let sum=0;for(const r of rows)sum+=r.flags[j];result[offset+j]=f(sum/n);}
 if([...result].some(v=>!Number.isFinite(v)))throw Error('Nonfinite descriptor');return result;
}
export function normalize(value,stats){
 if(value.length!==1375||stats.mean.length!==1375||stats.std.length!==1375||stats.std.some(v=>!(v>=.1-1e-7)))throw Error('MLP1375 normalization mismatch');
 return Float32Array.from(value,(v,i)=>Math.max(-5,Math.min(5,f(f(v-stats.mean[i])/stats.std[i]))));
}
