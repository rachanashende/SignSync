// Use the existing extension's locally bundled compatible TensorFlow.js instance.
import {loadFinalV3,frameFromLandmarks} from './runtime.mjs';
export async function attachFinalML({tf,authorizedAssets,subscribeLandmarks,onUpdate,onError}){
 const runtime=await loadFinalV3(tf,authorizedAssets,onUpdate);let busy=false;
 // Map relative URLs through chrome.runtime.getURL in YOUR config only after rights clearance.
 // subscribeLandmarks is supplied by Member3; no detector/camera is opened here.
 const unsubscribe=subscribeLandmarks(async ({leftHand,rightHand,pose,inferenceOk,timestampMs,width,height})=>{
  if(busy)return;busy=true;
  try{await runtime.observe(frameFromLandmarks({leftHand,rightHand,pose,inferenceOk},timestampMs),width,height);}
  catch(error){onError?.(error);}finally{busy=false;}
 });
 return {clear:()=>runtime.reset(),dispose:()=>{runtime.reset();unsubscribe?.();for(const lane of Object.values(runtime.lanes))lane.model.dispose();}};
}
