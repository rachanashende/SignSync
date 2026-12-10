// Real TRAIN raw->descriptor->normalization->model parity, not accuracy evidence.
(function(root){
 async function infer(tf,base){
  const get=async n=>{const r=await fetch(base+'/'+n);if(!r.ok)throw Error(n+' HTTP'+r.status);return r.json();};
  const [probes,norm]=await Promise.all(['probes.json','normalization.json'].map(get));
  const moduleURL=typeof module!=='undefined'&&module.exports?require('node:url').pathToFileURL(require('node:path').join(__dirname,'quick_six_preprocess.mjs')).href:base+'/quick_six_preprocess.mjs';
  const prep=await import(moduleURL);const model=await tf.loadLayersModel(base+'/tfjs/model.json');
  if(model.inputs[0].shape[1]!==1375||model.outputs[0].shape[1]!==8)throw Error('Incorrect model interface');
  let maxInputError=0,maxDescriptorError=0,maxAbsError=0;const cases=[];
  for(const r of probes.cases){
   const d=prep.descriptor(r.frames,r.width,r.height),input=prep.normalize(d,norm);
   let de=0,ie=0;for(let i=0;i<1375;i++){de=Math.max(de,Math.abs(d[i]-r.descriptor[i]));ie=Math.max(ie,Math.abs(input[i]-r.normalized[i]));}
   const x=tf.tensor2d(input,[1,1375]),y=model.predict(x),p=Array.from(await y.data());x.dispose();y.dispose();
   const error=Math.max(...p.map((v,i)=>Math.abs(v-r.probabilities[i])));
   if(p.some(v=>!Number.isFinite(v)||v<0)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>1e-4)throw Error('Invalid probabilities');
   maxInputError=Math.max(maxInputError,ie);maxDescriptorError=Math.max(maxDescriptorError,de);maxAbsError=Math.max(maxAbsError,error);
   cases.push({id:r.id,descriptorError:de,inputError:ie,probabilityError:error,passed:ie<=probes.atol&&error<=probes.atol});
  }
  model.dispose();return {passed:cases.length===8&&cases.every(c=>c.passed),backend:tf.getBackend(),tfjs:tf.version.tfjs,
   maxInputError,maxDescriptorError,maxAbsError,cases,recognitionAccuracy:null,scope:probes.scope};
 }
 if(typeof module!=='undefined'&&module.exports)module.exports={infer};else root.QuickSixParity={infer};
})(typeof globalThis!=='undefined'?globalThis:this);
