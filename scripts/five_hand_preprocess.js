// Pure hand-only preprocessing for the separate experimental 7-output model.
(function(root){
 const f=Math.fround,dot=(a,b)=>f(f(f(a[0]*b[0])+f(a[1]*b[1]))+f(a[2]*b[2]));
 const sub=(a,b)=>a.map((v,i)=>f(v-b[i])),norm=a=>f(Math.sqrt(dot(a,a)));
 function fromGeometry(geometry,normalization){
  if(geometry.length!==63||geometry.some(v=>!Number.isFinite(v)))throw Error('63 finite intrinsic XYZ required');
  const points=Array.from({length:21},(_,i)=>geometry.slice(i*3,i*3+3)),values=Array.from(geometry);
  for(let i=0;i<21;i++)for(let j=i+1;j<21;j++)values.push(norm(sub(points[i],points[j])));
  for(const finger of [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]]){
   for(let j=1;j<4;j++){const u=sub(points[finger[j-1]],points[finger[j]]),v=sub(points[finger[j+1]],points[finger[j]]);
    values.push(f(dot(u,v)/Math.max(f(norm(u)*norm(v)),f(1e-6))));}
  }
  if(normalization.mean.length!==288||normalization.std.length!==288||normalization.std.some(v=>!(v>0)))throw Error('Version-specific TRAIN normalization required');
  return values.map((v,i)=>f(f(v-normalization.mean[i])/normalization.std[i]));
 }
 function preprocess(hand,width,height,normalization){
  if(!Array.isArray(hand)||hand.length!==21||!(width>0&&height>0))throw Error('21 original image-space hand points and dimensions required');
  const p=hand.map(q=>Array.isArray(q)?q:[q.x,q.y,q.z]);
  if(p.some(q=>q.length!==3||q.some(v=>!Number.isFinite(v))))throw Error('Nonfinite hand coordinates');
  const scaled=p.map(q=>[q[0],q[1]*height/width,q[2]]),w=scaled[0];
  const scale=Math.sqrt([5,9,13,17].reduce((a,i)=>a+(scaled[i][0]-w[0])**2+(scaled[i][1]-w[1])**2,0)/4);
  if(!(scale>1e-4))return {valid:false,geometry:Array(63).fill(0),features:Array(288).fill(0)};
  const geometry=scaled.map(q=>q.map((v,i)=>f((v-w[i])/scale))).flat(),features=fromGeometry(geometry,normalization);
  return {valid:p.every(q=>q[0]>=.02&&q[0]<=.98&&q[1]>=.02&&q[1]<=.98),geometry,features};
 }
 class LetterAccumulator{
  constructor(){this.previous=-1;this.candidate=null;this.since=null;this.release=null;this.last=null;this.tokens=[];}
  update(t,p,valid=true){
   if(!Number.isInteger(t)||t<=this.previous||p.length!==7||p.some(v=>!Number.isFinite(v)||v<0)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>1e-4)throw Error('Invalid timestamp/probabilities');
   const gap=this.previous>=0?t-this.previous:0;this.previous=t;
   if(gap>250){this.candidate=null;this.since=null;this.release=null;}
   const order=Array.from({length:7},(_,i)=>i).sort((a,b)=>p[a]-p[b]||a-b),winner=order[6],confident=p[winner]>=.8&&p[winner]-p[order[5]]>=.25;
   if(!valid||(confident&&winner===1)){
    this.candidate=null;this.since=null;if(this.release===null)this.release=t;
    if(t-this.release>=(valid?250:500))this.last=null;return '';
   }
   this.release=null;
   if(!confident||winner<2){this.candidate=null;this.since=null;return '';}
   if(this.candidate!==winner){this.candidate=winner;this.since=t;}
   if(t-this.since>=250&&winner!==this.last){const letter=['','', 'B','M','S','I','T'][winner];this.tokens.push(letter);this.tokens=this.tokens.slice(-64);this.last=winner;return letter;}
   return '';
  }
  text(){return this.tokens.join('');}
  clear(){this.tokens=[];this.candidate=null;this.since=null;this.last=null;this.release=null;}
 }
 const api={preprocess,fromGeometry,LetterAccumulator};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.FiveHandPreprocess=api;
})(typeof globalThis!=='undefined'?globalThis:this);
