import { useState } from 'react';
import { BookHeart, Plus } from 'lucide-react';
import { api, post } from './api';
import { Badge, Button, ErrorBox, Loading } from './components';
import { useAction, useApi } from './hooks';
import { t } from './zh-CN';

const scenes:any={agree_view:t.politeAgree,respond_share:t.politeShare,thank:t.politeThank,care:t.politeCare,close:t.politeClose};
const empty={scene:'respond_share',text:'',reminder:''};

export default function PoliteLibraryPage({notify}:{notify:(value:string)=>void}){
 const entries=useApi<any[]>('/polite-library'),action=useAction();
 const [editId,setEditId]=useState<number|null>(null),[form,setForm]=useState({...empty}),[filter,setFilter]=useState('');
 const shown=(entries.data||[]).filter(item=>!filter||item.scene===filter);
 function edit(item:any){setEditId(item.id);setForm({scene:item.scene,text:item.text,reminder:item.reminder})}
 function reset(){setEditId(null);setForm({...empty})}
 async function save(){const value=await action.run(()=>editId?api(`/polite-library/${editId}`,{method:'PATCH',body:JSON.stringify(form)}):post('/polite-library',{...form,enabled:true}));if(value){reset();entries.refresh();notify(t.saved)}}
 async function toggle(item:any,enabled:boolean){await action.run(()=>api(`/polite-library/${item.id}`,{method:'PATCH',body:JSON.stringify({enabled})}));entries.refresh()}
 async function remove(item:any){await action.run(()=>api(`/polite-library/${item.id}`,{method:'DELETE'}));entries.refresh()}
 return <><section className="page-heading"><div><span className="eyebrow">{t.workspace}</span><h1>{t.politeLibrary}</h1><p>{t.politeLibrarySub}</p></div></section>
 <section className="panel polite-library-page"><div className="section-heading"><div><BookHeart size={22}/><div><h2>{t.politeManage}</h2><p>{t.politeLibraryRule}</p></div></div><select aria-label={t.politeScene} value={filter} onChange={e=>setFilter(e.target.value)}><option value="">{t.allScenes}</option>{Object.entries(scenes).map(([key,label])=><option value={key} key={key}>{label as string}</option>)}</select></div>
 {action.error&&<ErrorBox error={action.error}/>}<div className="polite-form"><select value={form.scene} onChange={e=>setForm({...form,scene:e.target.value})}>{Object.entries(scenes).map(([key,label])=><option value={key} key={key}>{label as string}</option>)}</select><input value={form.text} onChange={e=>setForm({...form,text:e.target.value})} placeholder={t.politeText}/><input value={form.reminder} onChange={e=>setForm({...form,reminder:e.target.value})} placeholder={t.politeReminder}/><div><Button primary disabled={action.busy||!form.text.trim()||!form.reminder.trim()} onClick={save}><Plus size={15}/>{editId?t.save:t.politeAdd}</Button>{editId&&<Button onClick={reset}>{t.cancel}</Button>}</div></div>
 {entries.loading?<Loading/>:entries.error?<ErrorBox error={entries.error} retry={entries.refresh}/>:<div className="polite-entry-list">{shown.map(item=><article key={item.id}><div><Badge tone={item.source==='builtin'?'muted':'purple'}>{item.source==='builtin'?t.politeBuiltin:t.politeUser}</Badge><strong>{item.text}</strong><small>{scenes[item.scene]} · {item.reminder}</small></div><label className="checkbox"><input type="checkbox" checked={item.enabled} onChange={e=>toggle(item,e.target.checked)}/>{item.enabled?t.enabled:t.disabled}</label>{item.source==='user'&&<><button className="text-button" onClick={()=>edit(item)}>{t.edit}</button><button className="text-button danger" onClick={()=>remove(item)}>{t.delete}</button></>}</article>)}</div>}</section></>
}
