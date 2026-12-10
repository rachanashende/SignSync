// Local-only revalidation using existing TF.js and parity checks. No installs.
const fs = require('node:fs'), path = require('node:path'), http = require('node:http');
const {spawn} = require('node:child_process');
const folder=path.resolve(process.argv[2]), mode=process.argv[3]||'node', backend=process.argv[4]||'cpu';
const config=JSON.parse(fs.readFileSync(path.join(folder,'runtime.json')));
const output=path.join(folder,mode==='node'?'node.json':`browser_${backend}.json`);
if(fs.existsSync(output))throw Error('Existing verification preserved');
const files=new Map();
for(const name of ['parity_checks.js','browser.html','probes.json','raw_probes.json','preprocess.mjs']){
 const file=path.join(folder,name);if(fs.existsSync(file))files.set('/'+name,file);
}
files.set('/tf.min.js',config.tfjs_bundle);
const graph=JSON.parse(fs.readFileSync(path.join(config.model_dir,'model.json')));
files.set('/tfjs/model.json',path.join(config.model_dir,'model.json'));
for(const group of graph.weightsManifest)for(const name of group.paths)files.set('/tfjs/'+name,path.join(config.model_dir,name));
let finish;const resultPromise=new Promise(resolve=>finish=resolve);
const server=http.createServer((req,res)=>{
 const pathname=new URL(req.url,'http://127.0.0.1').pathname;
 if(req.method==='POST'&&pathname==='/result'){
  let body='';req.on('data',part=>{body+=part;if(body.length>100000)req.destroy();});
  req.on('end',()=>{try{const value=JSON.parse(body);res.end('ok');finish(value);}catch{res.writeHead(400).end();}});return;
 }
 if(req.method!=='GET'||!files.has(pathname)){res.writeHead(404).end();return;}
 const types={'.js':'text/javascript','.mjs':'text/javascript','.html':'text/html','.json':'application/json','.bin':'application/octet-stream'};
 res.setHeader('Content-Type',types[path.extname(pathname)]||'application/octet-stream');res.setHeader('Cache-Control','no-store');
 fs.createReadStream(files.get(pathname)).pipe(res);
});
async function main(){
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const base='http://127.0.0.1:'+server.address().port;let result,child,timer;
 try{
  if(mode==='node'){
   const tf=require(config.tfjs_bundle);await tf.setBackend('cpu');await tf.ready();
   result={...await require(path.join(folder,'parity_checks.js')).infer(tf,base),node:process.version};
  }else{
   if(!fs.existsSync(config.browser))throw Error('Installed browser missing');
   child=spawn(config.browser,['--headless=new','--disable-background-networking','--no-first-run','--no-default-browser-check',
    '--user-data-dir='+path.join(folder,'profile_'+backend),base+'/browser.html?backend='+backend],{windowsHide:true,stdio:'ignore'});
   result=await Promise.race([resultPromise,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error('Browser parity timeout120s')),120000);
    child.once('error',reject);child.once('exit',code=>reject(Error('Dedicated browser exited:'+code)));
   })]);
  }
  fs.writeFileSync(output,JSON.stringify(result,null,2),{flag:'wx'});
  console.log(JSON.stringify({passed:result.passed,backend:result.backend,maxAbsError:result.maxAbsError,maxInputError:result.maxInputError,cases:result.cases?.length}));
  if(!result.passed)process.exitCode=1;
 }finally{
  clearTimeout(timer);
  if(child?.pid&&child.exitCode===null)await new Promise(resolve=>{
   spawn('taskkill.exe',['/PID',String(child.pid),'/T','/F'],{windowsHide:true,stdio:'ignore'}).once('exit',resolve);
  });
 }
}
main().catch(error=>{console.error(error);process.exitCode=1;}).finally(()=>server.close());
