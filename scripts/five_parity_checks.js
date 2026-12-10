// Numerical parity only. References are compared AFTER predictions, never decoded.
(function(root){
 const node=typeof module!=='undefined'&&module.exports;
 const prep=node?require('./five_hand_preprocess.js'):root.FiveHandPreprocess;
 const diff=(a,b)=>Math.max(0,...a.map((v,i)=>Math.abs(v-b[i])));
 async function infer(tf,base){
  const get=async p=>{const r=await fetch(base+'/'+p);if(!r.ok)throw Error(p+' HTTP'+r.status);return r.json();};
  const [probes,norm,sequences,labels]=await Promise.all(['probes.json','normalization.json','sequences.json','labels.json'].map(get));
  if(JSON.stringify(labels.index_to_class)!==JSON.stringify(['<blank>','<other>','B','M','S','I','T']))throw Error('Label order mismatch');
  const model=await tf.loadLayersModel(base+'/tfjs/model.json');
  if(model.inputs[0].shape[1]!==288||model.outputs[0].shape[1]!==7)throw Error('Different model interface');
  let maxInputError=0,maxAbsError=0,maxGeometryError=0;const cases=[],seqResults=[];
  for(const row of probes.cases){
   const input=prep.preprocess(row.hand,row.width,row.height,norm);
   const x=tf.tensor2d([input.features]),y=model.predict(x),p=Array.from(await y.data());x.dispose();y.dispose();
   const g=diff(input.geometry,row.geometry),f=diff(input.features,row.normalized),e=diff(p,row.probabilities);
   maxGeometryError=Math.max(maxGeometryError,g);maxInputError=Math.max(maxInputError,f);maxAbsError=Math.max(maxAbsError,e);
   cases.push({id:row.id,geometryError:g,featureError:f,probabilityError:e,passed:g<=1e-5&&f<=1e-4&&e<=1e-4});
  }
  for(const row of sequences.cases){
   const input=row.geometry.map(g=>prep.fromGeometry(g,norm));const x=tf.tensor2d(input),y=model.predict(x),data=await y.data();x.dispose();y.dispose();
   const decoder=new prep.LetterAccumulator();let error=0,validError=0,invalidError=0,worst=null;
   for(let i=0;i<input.length;i++){
    const p=Array.from(data.slice(i*7,i*7+7)),e=diff(p,row.probabilities[i]);
    if(e>=error){error=e;worst={frame:i,valid:row.valid[i],probabilities:p,reference:row.probabilities[i]};}
    if(row.valid[i])validError=Math.max(validError,e);else invalidError=Math.max(invalidError,e);
    decoder.update(row.timestamps[i],p,row.valid[i]);}
   const actual=decoder.text();maxAbsError=Math.max(maxAbsError,error);
   seqResults.push({id:row.id,frames:input.length,decoded:actual,expectedNativePrediction:row.native_model_decoded,probabilityError:error,maxValidError:validError,maxInvalidError:invalidError,worst,
                    passed:error<=1e-4&&actual===row.native_model_decoded});
  }
  model.dispose();return {passed:cases.every(c=>c.passed)&&seqResults.every(c=>c.passed),backend:tf.getBackend(),tfjs:tf.version.tfjs,
   maxInputError,maxGeometryError,maxAbsError,cases,sequences:seqResults,recognitionAccuracy:null,scope:'Private real-frame numerical preprocessing/inference/controller parity only'};
 }
 const api={infer};if(node)module.exports=api;else root.FiveParity=api;
})(typeof globalThis!=='undefined'?globalThis:this);
