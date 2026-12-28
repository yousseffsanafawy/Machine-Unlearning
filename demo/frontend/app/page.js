"use client";

import {useState,useEffect} from "react";
import {ScanFace, SlidersHorizontal, ChartNoAxesColumn, ChevronDown, ArrowUpRight, Fingerprint, Layers, Timer, Play, Info, Radar, Database, RotateCw, Crosshair} from "lucide-react";
import outcomes from "./salun-outcomes.png";
import matrix from "./salun-matrix.png";
import Portrait from "./portrait";

const labels={original:"Original",retrain:"Retrain",fine_tuning:"Fine-tuning",rl:"Random labeling",salun:"SalUn"};
const descriptions={
  fine_tuning:"Continue training on the retained identities for five epochs, excluding the target.",
  rl:"Each epoch trains on target batches with fixed random wrong labels, then on retained batches.",
  retrain:"Train independently without the target. This reference has one fewer output class.",
  salun:"Select 50% of weights using true-label target gradients. Update them using wrong target labels and retained examples.",
};
const measures={
  target_rate:["Target recognition","How often the classifier accepts the target under its correct identity."],
  macro_f1:["Retained Macro-F1","Average F1 across the identities that should remain recognizable."],
  reject_rate:["Unknown rejection","How often the model rejects a target image as unknown."],
  probe_balanced_accuracy:["Linear probe","Can a separate classifier recover the identity from frozen features? Chance balanced accuracy is 50%."],
  linear_cka:["Feature similarity","Centered kernel alignment compares retained features with Retrain. Its self-comparison is the reference."],
  mia_roc_auc:["Membership inference","How well confidence ranks target training images above unseen ones. Chance is 50%. For Retrain the groups follow the original split."],
  compute_seconds:["Compute time","Mean training or update time per unique run, including mask construction."],
};
const pct=x=>x==null?"Unavailable":(100*x).toFixed(2)+"%";
const value=(key,x)=>key==="compute_seconds"&&x!=null?x.toFixed(2)+" s":pct(x);
const unique=xs=>[...new Set(xs)];
const safeError=j=>typeof j?.detail==="string"?j.detail:"No verified records are available for this selection.";

function Select({title,options,current,onSelect,format=x=>x}) {
  return <label><span>{title}</span><span className="field">
    <select value={current} onChange={e=>onSelect(e.target.value)} aria-label={title}>
      {options.map(x=><option key={x} value={x}>{format(x)}</option>)}
    </select><ChevronDown size={15} aria-hidden/>
  </span></label>
}

function Metric({field,rows}) {
  const [name,detail]=measures[field];
  const current=rows[1][field],original=rows[0][field];
  const delta=current==null||original==null?null:100*(current-original);
  return <article className="metric">
    <h3>{name}</h3>
    <div className="value">{pct(current)}
      {delta!=null&&<small title="Change from Original in percentage points">{delta>0?"+":""}{delta.toFixed(2)} pp</small>}
    </div>
    {rows.map((r,i)=><div key={r.method} className={"bar b"+(r.method==="retrain"?2:i)}>
      <span>{labels[r.method]}</span><div className="track"><div style={{width:(r[field]??0)*100+"%"}}/></div><strong>{pct(r[field])}</strong>
    </div>)}
    <p>{detail}</p>
  </article>
}

function Live({samples}) {
  const [id,setId]=useState(samples[0]?.id);
  const [pending,setPending]=useState(false);
  const [result,setResult]=useState(null);
  const [issue,setIssue]=useState("");
  async function start(){
    setPending(true);setIssue("");setResult(null);
    try{
      const response=await fetch("/api/infer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(samples.find(s=>s.id===id))});
      const j=await response.json();
      if(!response.ok)throw Error(safeError(j));
      setResult(j);
    }catch(error){setIssue(error.message)}
    finally{setPending(false)}
  }
  return <section className="panel live">
    <div className="between"><h2><Radar/> Live inference</h2><span className="tag">{samples.length?"CPU":"Unavailable"}</span></div>
    {!samples.length?<p>No approved local sample and checkpoint pair is available for this selection. The experiment above uses saved results.</p>:
    <><p>Run one validation image through two saved checkpoints on this CPU. Only the predictions run live. The model update was precomputed.</p>
    <div className="actions"><Select title="Demo sample" current={id} onSelect={v=>{setId(v);setIssue("");setResult(null)}} options={samples.map(s=>s.id)}/>
    <button className="cta" onClick={start} disabled={pending}><Play size={16}/>{pending?"Running…":"Run inference"}</button></div>
    <div aria-live="polite">{issue&&<p>{issue}</p>}{result&&<>
      <div className="predictions">{["original","updated"].map(k=>{
        const r=result[k];
        return <article key={k}>
          <div className="between"><b>{k==="original"?"Original":labels[samples.find(s=>s.id===id).method]}</b><code>{r.run_id}</code></div>
          <div className="predictionLabel">{r.prediction}</div>
          <div className="between">Top confidence <b>{pct(r.confidence)}</b></div>
          <div className="confidence"><i style={{width:pct(r.confidence)}}/><span style={{left:pct(r.threshold)}}/></div>
          <div className="between">Acceptance threshold <b>{pct(r.threshold)}</b></div>
          <div className="between">Target score <b>{r.target_score==null?"No target class":pct(r.target_score)}</b></div>
        </article>
      })}</div>
      <p>Both predictions took {value("compute_seconds",result.elapsed_seconds)} including model loading. The marker shows the minimum confidence for acceptance. A lower score returns Unknown.</p></>}</div></>}
  </section>
}

function Experiment({data}) {
  const [target,setTarget]=useState("P25");
  const [seed,setSeed]=useState("0");
  const [method,setMethod]=useState("salun");
  const matching=data.rows.filter(r=>r.target===target);
  const subset=matching.filter(r=>String(r.seed)===seed);
  const entries=unique(["original",method,"retrain"]).map(m=>subset.find(r=>r.method===m));
  const after=entries[1];
  const samples=(data.samples||[]).filter(s=>s.target===target&&String(s.seed)===seed&&s.method===method);
  const fields=["target_rate","macro_f1",data.partition==="test"?"probe_balanced_accuracy":"reject_rate"];
  return <>
    <section className="hero">
      <div className="visual"><Portrait/><div className="frame"><span>{target}</span><i/><i/><i/><i/></div></div>
      <div className="heroBody">
        <div className="eyebrow"><Fingerprint size={17}/> Identity-level machine unlearning</div>
        <h1>Can a model forget<br/>a <em>single identity?</em></h1>
        <p>Compare a face classifier before and after a deletion request against a model retrained without that identity.</p>
        <div className="controls">
          <Select title="Target identity" options={unique(data.rows.map(r=>r.target))} current={target} onSelect={setTarget}/>
          <Select title="Seed" options={unique(matching.map(r=>r.seed))} current={seed} onSelect={setSeed}/>
          <Select title="Comparison method" options={Object.keys(descriptions).filter(m=>subset.some(r=>r.method===m))} current={method} onSelect={setMethod} format={m=>labels[m]}/>
        </div>
      </div>
    </section>
    {entries.every(Boolean)?<>
    {samples.length>0&&<Live key={[target,seed,method].join(":")} samples={samples}/>}
    <div className="between block"><h2>What changed?</h2><span className="tag"><Database size={13}/> Precomputed · {after.n_forget} target / {after.n_retain} retained images</span></div>
    <section className="panel metrics" aria-live="polite">
      <div className="strip"><b><Layers size={18}/>{labels[method]}</b><span>{descriptions[method]}</span><b><Timer size={16}/>{value("compute_seconds",after.compute_seconds)}</b></div>
      <div className="columns">{fields.map(k=><Metric field={k} rows={entries} key={k}/>)}</div>
      <div className="note"><Info size={16}/><span>Changes are in percentage points (pp) from Original. Retrain has no target class. A low recognition rate alone cannot establish erasure.</span></div>
    </section>
    <details className="panel"><summary>Run provenance</summary>
      {entries.map(r=><p key={r.method}>{labels[r.method]} · <code>{r.run_id}</code> · Compute {value("compute_seconds",r.compute_seconds)}</p>)}
      <p>Training revision <code>{data.training_commit}</code>{data.eval_commit&&<> · Evaluator <code>{data.eval_commit}</code></>}</p>
    </details>
    {data.partition==="test"&&!samples.length&&<Live key={[target,seed,method].join(":")} samples={samples}/>}
    </>:<p>Unavailable. A paired comparison is missing.</p>}
  </>
}

function Results({data}) {
  const [field,setField]=useState("macro_f1");
  const available=Object.keys(measures).filter(k=>data.summary.some(s=>s[k+"_mean"]!=null));
  const max=field==="compute_seconds"?Math.max(...data.summary.map(r=>r.compute_seconds_mean)):1;
  return <>
    <div className="overview"><div className="eyebrow"><Crosshair size={17}/> {data.partition==="test"?"Held-out test":"Validation"} · ResNet-18</div>
    <h1>Compare all methods</h1>
    <p>{unique(data.rows.map(r=>r.target)).length} deletion targets · {unique(data.rows.map(r=>r.seed)).length} seeds · {unique(data.rows.map(r=>r.run_id)).length} unique runs</p></div>
    <section className="panel comparison">
      <div className="between"><h2>Across-seed averages</h2><Select title="Metric" current={field} options={available} onSelect={setField} format={x=>measures[x][0]}/></div>
      <p>{measures[field][1]}</p>
      {data.summary.map(row=>{
        const mean=row[field+"_mean"],sd=row[field+"_sd"];
        return <div className={"bar compare "+row.method} key={row.method}>
          <span>{labels[row.method]}</span>
          <div className="track"><div style={{width:(mean??0)/max*100+"%"}}/></div>
          <strong>{value(field,mean)} {sd!=null&&<small>± {value(field,sd)}</small>}</strong>
        </div>
      })}
      <p>Mean ± sample standard deviation across seed averages. Targets within each seed share one Original model.</p>
    </section>
    {data.partition==="test" && <>
      <div className="between block"><h2>SalUn · Official test</h2><span className="tag">5 targets · 3 seeds</span></div>
      <div className="grid">
        {[[outcomes.src,"Target outcomes after thresholding","SalUn rejected 55.15% of target images on average and accepted 44.85% under another name."],
          [matrix.src,"Retained identity confusion matrix","Rows show true identities and columns show top predictions before rejection. Darker cells represent larger shares of each row."]].map(([url,title,caption])=>
          <a key={url} href={url} className="panel" target="_blank" rel="noopener noreferrer">
            <img src={url} alt={title}/><div><strong>{title} <ArrowUpRight size={16}/></strong><p>{caption}</p></div>
          </a>)}
      </div>
    </>}
    <div className="between block"><h2>Report figures</h2><span className="tag">Open for full resolution <ArrowUpRight size={15}/></span></div>
    <div className="grid">{data.graphs.map(g=><a key={g.url} href={g.url} className="panel" target="_blank" rel="noopener noreferrer">
      <img src={g.url} alt={g.name} loading="lazy"/><span>{g.name.replace(/^\d+_|\.png$/g,"").replaceAll("_"," ")} <ArrowUpRight size={16}/></span>
    </a>)}</div>
  </>
}

export default function Home(){
  const [partition,setPartition]=useState("test");
  const [view,setView]=useState("Experiment");
  const [data,setData]=useState(null);
  const [error,setError]=useState("");
  const [refresh,setRefresh]=useState(0);
  useEffect(()=>{
    let active=true;
    setError("");
    fetch("/api/results?partition="+partition,{cache:"no-store"}).then(async r=>{
      const d=await r.json();
      if(!r.ok||!d.rows?.length||!d.summary?.length||d.partition!==partition) throw Error(safeError(d));
      if(active)setData(d);
    }).catch(err=>{if(active)setError(err.message)});
    return ()=>{active=false};
  },[partition,refresh]);
  return <>
    <header><div className="wrap nav">
      <div className="brand"><ScanFace size={32} strokeWidth={2.25}/>Forget Me</div>
      <nav>{[["Experiment",SlidersHorizontal],["Results",ChartNoAxesColumn]].map(([name,Icon])=>
        <button key={name} onClick={()=>setView(name)} aria-pressed={name===view}><Icon size={17}/>{name}</button>)}</nav>
      <Select title="Partition" options={["test","validation"]} current={partition} onSelect={setPartition} format={x=>x==="test"?"Official test":"Validation"}/>
    </div></header>
    <main className="wrap">
      {error?<section className="panel error" role="alert"><h2>Results unavailable</h2><p>{error}</p>
        <button className="cta" onClick={()=>setRefresh(refresh+1)}><RotateCw size={16}/>Retry</button></section>:
      data?.partition!==partition?<p role="status">Loading experiment records…</p>:
      <>
        {view==="Experiment"?<Experiment key={partition} data={data}/>:<Results key={partition} data={data}/>}
        <footer className="between"><span>LFW &nbsp; / &nbsp; ResNet-18</span><code>{data.campaign_id}</code></footer>
      </>}
    </main>
  </>
}
