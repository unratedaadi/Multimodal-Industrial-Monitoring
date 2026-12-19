import React, {useEffect, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
type Inspection = {event_id:string;product_id:string;batch_id:string;label:number|null;rgb_score:number|null;depth_score:number|null;fused_score:number|null};
function App(){
 const [rows,setRows]=useState<Inspection[]>([]);const [error,setError]=useState('');
 useEffect(()=>{fetch('/api/inspections').then(r=>{if(!r.ok)throw Error('API unavailable');return r.json()}).then(setRows).catch(e=>setError(e.message))},[]);
 return <main><header><span>INDUSTRIAL RESEARCH</span><h1>Product inspection</h1><p>RGB + 3D research workspace</p></header><section><h2>Inspection history</h2><p>Scores appear only after verified model inference. No demo metrics are presented as factory results.</p>{error&&<div role="alert">{error}</div>}<table><thead><tr><th>Event</th><th>Product</th><th>Batch</th><th>Label</th><th>RGB</th><th>Depth</th><th>Fusion</th></tr></thead><tbody>{rows.map(r=><tr key={r.event_id}><td>{r.event_id}</td><td>{r.product_id}</td><td>{r.batch_id}</td><td>{r.label===null?'—':r.label?'Defective':'Normal'}</td><td>{r.rgb_score??'—'}</td><td>{r.depth_score??'—'}</td><td>{r.fused_score??'—'}</td></tr>)}</tbody></table>{!rows.length&&!error&&<p>No inspections recorded.</p>}</section></main>
}
createRoot(document.getElementById('root')!).render(<App/>);
