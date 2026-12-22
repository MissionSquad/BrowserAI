export const DECISION_CACHE="browserai-decision-v1";
export async function decisionCacheStatus(){
  const keys=typeof caches!=="undefined" && await caches.has(DECISION_CACHE)?await (await caches.open(DECISION_CACHE)).keys():[];
  const manifests=keys.filter(k=>k.url.endsWith('/manifest.json'));
  const urls=new Set(keys.map(k=>k.url));
  let downloaded=false;
  for(const key of manifests){
    const res=await (await caches.open(DECISION_CACHE)).match(key);
    if(!res)continue;
    const m=await res.json();
    if([...m.shards,"model.onnx","tokenizer.json","tokenizer_config.json","recipe.json"].every(p=>urls.has(new URL(p,key.url).href)))downloaded=true;
  }
  return {downloaded,matchedEntries:keys.length,storageKinds:keys.length?['cache-storage']:[],sampleKeys:manifests.map(k=>k.url)};
}
export async function deleteDecisionCache(){
  const supported=typeof caches!=="undefined";
  return {kind:'cache-storage' as const,name:DECISION_CACHE,supported,cleared:supported&&await caches.delete(DECISION_CACHE)};
}
