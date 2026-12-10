// Exact float32 Dense weights; installed TF.js only. No converter or downloads.
const fs=require('node:fs'),path=require('node:path');
(async()=>{
 const root=path.resolve(process.argv[2]);const config=JSON.parse(fs.readFileSync(path.join(root,'runtime.json')));
 const tf=require(config.tfjs_bundle);await tf.setBackend('cpu');await tf.ready();
 const w=JSON.parse(fs.readFileSync(path.join(root,'weights.json'))),out=path.join(root,'tfjs');
 if(fs.existsSync(out))throw Error('Existing TF.js export preserved');
 const model=tf.sequential({name:'personal_five_letters_experimental'});
 model.add(tf.layers.dense({name:'hand_hidden',inputShape:[288],units:32,activation:'relu'}));
 model.add(tf.layers.dense({name:'letter_scores',units:7,activation:'softmax'}));
 const weights=[tf.tensor2d(w.w1),tf.tensor1d(w.b1),tf.tensor2d(w.w2),tf.tensor1d(w.b2)];model.setWeights(weights);weights.forEach(t=>t.dispose());
 fs.mkdirSync(out);
 await model.save(tf.io.withSaveHandler(async a=>{
  const data=Array.isArray(a.weightData)?Buffer.concat(a.weightData.map(b=>Buffer.from(b))):Buffer.from(a.weightData);
  fs.writeFileSync(path.join(out,'group1-shard1of1.bin'),data,{flag:'wx'});
  fs.writeFileSync(path.join(out,'model.json'),JSON.stringify({format:'layers-model',generatedBy:'TensorFlow.js '+tf.version.tfjs,
   convertedBy:'Exact local NumPy float32 Dense bridge; no retraining',modelTopology:a.modelTopology,
   weightsManifest:[{paths:['group1-shard1of1.bin'],weights:a.weightSpecs}]}),{flag:'wx'});
  return {modelArtifactsInfo:tf.io.getModelArtifactsInfoForJSON(a)};
 }));
 console.log(JSON.stringify({tfjs:tf.version.tfjs,input:model.inputs[0].shape,output:model.outputs[0].shape,export:out}));model.dispose();
})().catch(e=>{console.error(e);process.exitCode=1});
