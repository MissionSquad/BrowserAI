import {DECISION_CACHE} from './cache.js';
/// <reference path="../tdt/runtime-types.d.ts" />
import * as ort from "onnxruntime-tdt/webgpu";
import {Tokenizer} from "@huggingface/tokenizers";
import {branches,parseDecisionJSON,score,type Recipe,type DecisionRequest,type DecisionResult} from "./lg.js";

type FileSpec={bytes:number;sha256:string};
type Input={name:string;dtype:string;dims:(string|number)[]};
type Manifest={version:number;recipe:string;build:{limit:number};files:Record<string,FileSpec>;inputs:Input[];shards:string[];candidateIds:number[];output:string};
export type DecisionOptions={baseUrl:string;wasmBaseUrl:string;cache?:boolean;signal?:AbortSignal;progress?:(value:number,file:string)=>void};
export interface DecisionHandle{
  decide(request:DecisionRequest|string,signal?:AbortSignal):Promise<DecisionResult>;
  dispose():Promise<void>;
}

function tensor(input:Input,ids:number[]){
  const dims=input.dims.map(d=>{
    if(typeof d==='number')return d;
    switch(d){
      case 'batch_size':return 1;
      case 'past_sequence_length':return 0;
      case 'kv_cache_dim':return 256;
      case 'total_sequence_length':case 'sequence_length':return ids.length;
      default:throw new Error('Unsupported dimension '+d);
    }
  });
  const n=dims.reduce((a,b)=>a*b,1);
  const values=(i:number)=>input.name==='input_ids'?ids[i]:input.name==='attention_mask'?1:i%ids.length;
  switch(input.dtype){
    case 'int64':return new ort.Tensor('int64',BigInt64Array.from({length:n},(_,i)=>BigInt(values(i))),dims);
    case 'int32':return new ort.Tensor('int32',Int32Array.from({length:n},(_,i)=>values(i)),dims);
    case 'float16':return new ort.Tensor('float16',new Uint16Array(n),dims);
    case 'float':return new ort.Tensor('float32',new Float32Array(n),dims);
    default:throw new Error('Unknown graph input type '+input.dtype);
  }
}

export async function loadDecision(options:DecisionOptions):Promise<DecisionHandle>{
  const {signal,progress}=options;
  const base=new URL(options.baseUrl.replace(/\/?$/,'/'),location.href);
  const wasm=new URL(options.wasmBaseUrl.replace(/\/?$/,'/'),location.href);
  if(base.origin!==location.origin||wasm.origin!==location.origin)throw new Error('Host the model and runtime on the same origin');
  const cache=options.cache!==false&&typeof caches!=='undefined'?await caches.open(DECISION_CACHE):undefined;
  const read=async(file:string,spec?:FileSpec)=>{
    signal?.throwIfAborted();
    if(!/^[a-zA-Z0-9_-][\w.\-]*$/.test(file))throw new Error('Invalid artifact name');
    const url=new URL(file,base).href;
    const hit=await cache?.match(url);
    const response=hit??await fetch(url,{signal,redirect:'error'});
    if(!response.ok)throw new Error('Decision artifact unavailable: '+file);
    const data=await response.arrayBuffer();
    if(spec){
      const h=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),v=>v.toString(16).padStart(2,'0')).join('');
      if(data.byteLength!==spec.bytes||h!==spec.sha256){
        await cache?.delete(url);
        throw new Error('Integrity error: '+file);
      }
    }else if(file!=='manifest.json')throw new Error('Missing integrity metadata');
    if(!hit&&cache)await cache.put(url,new Response(data));
    return new Uint8Array(data);
  };
  const decode=(data:Uint8Array)=>JSON.parse(new TextDecoder().decode(data));
  const m:Manifest=decode(await read('manifest.json'));
  if(m.version!==1||m.recipe!=='lg'||m.output!=='lg_logits')throw new Error('Unsupported decision graph');
  let i=0;
  const artifact=async(file:string)=>{
    const result=await read(file,m.files[file]);
    progress?.(++i/(m.shards.length+5),file);
    return result;
  };
  const recipe:Recipe=decode(await artifact('recipe.json'));
  const tokenizer=new Tokenizer(decode(await artifact('tokenizer.json')),decode(await artifact('tokenizer_config.json')));
  const externalData=[];
  for(const path of m.shards)externalData.push({path,data:await artifact(path)});
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=wasm.href;
  const session=await ort.InferenceSession.create(await artifact('model.onnx'),{executionProviders:['webgpu'],externalData});
  externalData.length=0;
  const rows=new Map(m.candidateIds.map((id,i)=>[id,i]));
  let closed=false;
  if(signal?.aborted){await session.release();signal.throwIfAborted();}
  progress?.(1,'ready');
  return {
    async decide(request,abort){
      if(closed)throw new Error('Decision model unloaded');
      abort?.throwIfAborted();
      const plan=branches(typeof request==='string'?parseDecisionJSON(request):request,recipe,tokenizer,m.build.limit);
      const result:DecisionResult=Object.create(null);
      for(const b of plan){
        abort?.throwIfAborted();
        const feeds=Object.fromEntries(m.inputs.map(x=>[x.name,tensor(x,b.ids)]));
        try{
          const outputs=await session.run(feeds,[m.output]);
          const output=outputs[m.output];
          try{
            abort?.throwIfAborted();
            if(output.type!=='float32'||output.size!==rows.size)throw new Error('Unexpected decision output shape');
            const values=output.data as Float32Array;
            result[b.key]=score(b,b.candidates.map(id=>values[rows.get(id)??-1]));
          }finally{output.dispose();}
        }finally{for(const value of Object.values(feeds))value.dispose();}
      }
      return result;
    },
    async dispose(){if(!closed){closed=true;await session.release();}}
  };
}
