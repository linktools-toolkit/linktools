// Lightweight DOM interaction contract tests. This is not a browser/layout test.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto} from 'node:crypto';
import {resolve} from 'node:path';

const readOnly=process.argv[3]==='readonly';
const root=process.argv[2], html=readFileSync(resolve(root,'index.html'),'utf8');
class Element {
  constructor(tag='div') {
    this.tagName=tag.toUpperCase();this.children=[];this.dataset={};this.style={};this.hidden=false;this.disabled=false;
    this.isConnected=false;this.value='';this.checked=false;this.open=false;this.className='';this.scrollTop=0;this.clientHeight=300;this._text='';
    if(this.tagName==='DETAILS')Object.defineProperty(this,'name',{get:()=>this.getAttribute('name') || '',set:value=>this.setAttribute('name',typeof value==='object'?'[object HTMLElement]':value)});
    this.classList={toggle:(name,on)=>{const names=new Set(this.className.split(' ').filter(Boolean));if(on??!names.has(name))names.add(name);else names.delete(name);this.className=[...names].join(' ');},remove:name=>this.classList.toggle(name,false),add:name=>this.classList.toggle(name,true)};
  }
  get id(){return this._id;}
  set id(value){this._id=value;nodes.set(value,this);}
  get textContent(){return this._text+this.children.map(child=>child.textContent || '').join('');}
  set textContent(value){this.replaceChildren();this._text=String(value);}
  set innerHTML(value){this.html=String(value);this.textContent=this.html.replace(/<[^>]*>/g,'').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&amp;','&');}
  get innerHTML(){return this.html || '';}
  get scrollHeight(){return this.children.length*80;}
  connect(value){this.isConnected=value;if(this.id){if(value)nodes.set(this.id,this);else if(nodes.get(this.id)===this)nodes.delete(this.id);}this.children.forEach(child=>child.connect?.(value));if(!value && document.activeElement===this)document.activeElement=null;}
  append(...children){children.forEach(child=>{if(child.parentElement)child.parentElement.children=child.parentElement.children.filter(item=>item!==child);});this.children.push(...children);children.forEach(child=>{child.parentElement=this;child.connect?.(this.isConnected);});}
  insertBefore(child,anchor){if(anchor===null){this.append(child);return;}const index=this.children.indexOf(anchor);assert.ok(index>=0);this.children.splice(index,0,child);child.parentElement=this;child.connect(this.isConnected);}
  replaceWith(replacement){if(this.parentElement){this.parentElement.insertBefore(replacement,this);this.remove();}}
  remove(){if(this.parentElement)this.parentElement.children=this.parentElement.children.filter(item=>item!==this);this.parentElement=null;this.connect(false);}
  replaceChildren(...children){this.children.forEach(child=>child.connect?.(false));this._text='';this.children=[];this.append(...children);}
  contains(node){return node===this || this.children.some(child=>child.contains?.(node));}
  querySelector(selector){if(selector===':scope > .empty')return this.children.find(child=>child.className?.split(' ').includes('empty')) || null;return this.querySelectorAll(selector)[0] || null;}
  querySelectorAll(selector){const matches=[];for(const child of this.children){if(selector==='[data-request-focus]' && child.dataset?.requestFocus || selector.startsWith('.') && child.className?.split(' ').includes(selector.slice(1)))matches.push(child);matches.push(...(child.querySelectorAll?.(selector)||[]));}return matches;}
  focus(){document.activeElement=this;}
  addEventListener(name,listener){this.listeners ??= new Map();this.listeners.set(name,listener);}
  scrollIntoView(){}
  setAttribute(name,value){this.attributes ??= {};this.attributes[name]=String(value);}
  getAttribute(name){return this.attributes?.[name];}
  showModal(){this.open=true;}
  close(){this.open=false;}
  click(){if(!this.disabled)return this.onclick?.({preventDefault(){},target:this});}
  requestSubmit(){return this.onsubmit?.({preventDefault(){},submitter:new Element('button')});}
}
const nodes=new Map(),all=[];
for(const match of html.matchAll(/<([a-z][a-z0-9-]*)\b([^>]*)>/gi)){
  const node=new Element(match[1]);
  for(const attribute of match[2].matchAll(/([a-z][a-z0-9-]*)(?:="([^"]*)")?/gi)){
    const [,name,value='']=attribute;
    if(name==='id'){node.id=value;nodes.set(value,node);}
    else if(name.startsWith('data-'))node.dataset[name.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase())]=value;
    else if(name==='value')node.value=value;
    else if(name.startsWith('aria-'))node.setAttribute(name,value);
    else if(name==='class')node.className=value;
    else if(name==='hidden')node.hidden=true;
  }
  node.isConnected=true;all.push(node);
}
const handlers=new Map();
const documentEvents=new EventTarget();
globalThis.document={getElementById:id=>nodes.get(id)?.isConnected?nodes.get(id):null,createElement:tag=>new Element(tag),querySelectorAll:selector=>all.filter(node=>Object.hasOwn(node.dataset,selector.slice(6,-1))),addEventListener:documentEvents.addEventListener.bind(documentEvents)};
globalThis.window={addEventListener:(name,handler)=>{if(!handlers.has(name))handlers.set(name,[]);handlers.get(name).push(handler);}};
globalThis.requestAnimationFrame=callback=>setTimeout(()=>callback(performance.now()),0);
globalThis.cancelAnimationFrame=clearTimeout;
let hash='',hashChanged=Promise.resolve();
globalThis.location={get hash(){return hash;},set hash(value){hash=value;hashChanged=Promise.resolve().then(()=>Promise.all(handlers.get('hashchange')?.map(handler=>handler()) || []));}};
let counter=0;Object.defineProperty(globalThis,"crypto",{value:{randomUUID:()=>`request-${++counter}`,getRandomValues:bytes=>webcrypto.getRandomValues(bytes)},configurable:true});globalThis.confirm=()=>true;globalThis.prompt=()=> 'Retry prompt';
const networkFailures=new Set(),calls=[],delays=new Map(),timelineOverrides=new Map(),streamBlocks=new Map(),detailResponses=new Map(),unavailableTimelines=new Set();
const info=(id,session_id=id[0])=>({execution_id:id,agent_id:'default',session_id,status:'SUCCEEDED',binding_kind:'agent',lineage_kind:'ROOT',created_at:'2026-01-01T00:00:00Z',started_at:'2026-01-01T00:00:00Z',terminal_at:'2026-01-01T00:00:01Z'});
const sessionSources=[];
function notifySession(id) {
  queueMicrotask(()=>sessionSources.filter(source=>!source.closed && source.id===id).forEach(source=>source.snapshot()));
}
class SessionFixtures extends Map {
  set(id,value) {
    const record={...value,active_execution_id:value.active_execution_id ?? null};
    for(const key of Object.keys(record)) {
      let field=record[key];
      Object.defineProperty(record,key,{enumerable:true,configurable:true,
        get(){return field;},set(value){field=value;notifySession(id);}});
    }
    super.set(id,record);
    notifySession(id);return this;
  }
}
const sessions=new SessionFixtures(['a','b'].map(id=>[id,{session_id:id,agent_id:'default',status:'OPEN',revision:0,history_quality:'complete',metadata:{title:id==='a'?'Alpha':'Beta'}}]));
globalThis.EventSource=class {
  constructor(url) {
    this.url=new URL(url,'http://localhost');this.id=this.url.searchParams.get('session_id');this.listeners=new Map();
    sessionSources.push(this);queueMicrotask(()=>{if(!this.closed)this.snapshot();});
  }
  addEventListener(name,callback){this.listeners.set(name,callback);}
  snapshot(){
    const value=sessions.get(this.id);
    if(!value)return;
    const id=value.active_execution_id ?? null;
    this.onmessage?.({data:JSON.stringify({status:value.status,revision:value.revision,active_execution_id:id,local_execution:value.local_execution})});
    if(this.url.searchParams.get('view')!=='chat' || !id || value.local_execution===false || this.owner===id)return;
    this.owner=id;
    const block=streamBlocks.get(id);
    if(!block)return;
    const decoder=new TextDecoder();let pending='',ended=false;
    block.resumeCursor=this.lastExecution===id?this.lastCursor:null;
    block.controller={
      enqueue:bytes=>{
        pending+=decoder.decode(bytes,{stream:true});
        let boundary;
        while((boundary=pending.indexOf('\n\n'))>=0){
          const lines=pending.slice(0,boundary).split('\n');pending=pending.slice(boundary+2);
          const event=lines.find(line=>line.startsWith('event: '))?.slice(7) || 'message';
          const data=JSON.parse(lines.find(line=>line.startsWith('data: ')).slice(6));
          if(event==='snapshot' || event==='observation_error')ended=true;
          const wireId=lines.find(line=>line.startsWith('id: '))?.slice(4);
          if(wireId)[this.lastExecution,this.lastCursor]=JSON.parse(wireId);
          if(data.cursor){this.lastExecution=id;this.lastCursor=data.cursor;delete data.cursor;}
          if(event==='text' || event==='thinking')this.listeners.get(event)?.({data:JSON.stringify(data),lastEventId:wireId});
          else this.execution(id,event,data);
        }
      },
      close:()=>{if(!ended && this.owner===id)this.disconnect();},
      error:()=>{if(this.owner===id)this.disconnect();}
    };
  }
  disconnect(){
    this.onerror?.();this.owner=null;
    setTimeout(()=>{if(!this.closed)this.snapshot();},0);
  }
  execution(execution_id,event,data){if(!this.closed)this.listeners.get('execution')?.({data:JSON.stringify({execution_id,event,data})});}
  process(execution_id,item){this.listeners.get('session_process')?.({data:JSON.stringify({execution_id,item})});}
  close(){this.closed=true;}
};
const executions=new Map([['a-run',info('a-run')],['b-run',info('b-run')]]);
const timeline=id=>timelineOverrides.get(id) || ({items:[{execution_id:`${id}-run`,status:'SUCCEEDED',created_at:'2026-01-01T00:00:00Z',user_input:`${id} question`,conversation_committed:true,items:[{item_kind:'assistant',content:`${id} answer`}]}],next_cursor:null});
function response(value,status=200){return new Response(JSON.stringify(value),{status,headers:{'Content-Type':'application/json'}});}
function deferred(path){
  let release,reject,started;
  const promise=new Promise((resolve,fail)=>{release=resolve;reject=fail;});
  const requested=new Promise(resolve=>{started=resolve;});
  delays.set(path,{promise,started});
  const resolve=(value,status=200)=>{delays.delete(path);release(response(value,status));};
  resolve.reject=error=>{delays.delete(path);reject(error);};resolve.requested=requested;
  return resolve;
}
let forkAttempts=0,cancelAttempts=0,endMode=null,turnSessions=false,turnTrace=false;
globalThis.fetch=async(path,options={})=>{
  const url=new URL(path,'http://127.0.0.1:8765'),key=url.pathname==='/api/session'?'/api/sessions/'+url.searchParams.get('session_id'):url.pathname.startsWith('/api/session/')?'/api/sessions/'+url.searchParams.get('session_id')+url.pathname.slice('/api/session'.length):url.pathname,method=options.method || 'GET',body=options.body?JSON.parse(options.body):null;
  calls.push({key,method,body,signal:options.signal,query:{...Object.fromEntries(url.searchParams),identities:url.searchParams.getAll('identity')}});
  if(networkFailures.has(method+' '+key))throw new Error('Runtime read unavailable');
  if(delays.has(method+' '+key)){const pending=delays.get(method+' '+key);pending.started();return pending.promise;}
  if(key==='/api/config')return response({asset_root:'/workspace/.linktools',runtime:{namespace:'actual-runtime',tenant_id:'actual-tenant',storage:[],metrics:{enabled:false}},read_only:readOnly,turn_sessions:turnSessions,turn_trace:turnTrace,turn_model_messages:turnTrace,memory_scope:'default',capabilities:[{kind:'agent',id:'default',revision:1}],metric_names:[]});
  if(key==='/api/sessions'&&method==='GET')return response({items:[...sessions.values()],next_cursor:null});
  if(key==='/api/executions' && url.searchParams.has('parent_execution_id') && detailResponses.has(key))
    return response(detailResponses.get(key)(url));
  if(key==='/api/executions' && endMode?.listError)throw new Error('list unavailable');
  if(key==='/api/executions')return response({items:[...executions.values()],next_cursor:null,recent_scan:url.searchParams.get('recent')==='true'});
  if(detailResponses.has(key)){const value=detailResponses.get(key),result=typeof value==='function'?value(url):value;return result instanceof Response?result:response(result);}
  if(key==='/api/metrics')return response({items:[]});
  if(url.pathname==='/api/session'){
    const id=url.searchParams.get('session_id'),executionId=url.searchParams.get('execution_id');
    if(url.searchParams.get('include_timeline')==='false')return response({session:sessions.get(id),timeline:null});
    if(unavailableTimelines.has(id))return response({code:'SESSION_HISTORY_UNAVAILABLE'},503);
    const page=timeline(id),recent=url.searchParams.get('limit')==='1';
    const history=executionId?{items:page.items.filter(turn=>turn.execution_id===executionId),next_cursor:null}
      :recent?{items:page.items.slice(-1),next_cursor:null}:page;
    return response({session:sessions.get(id),timeline:history});
  }
  const execution=key.match(/^\/api\/executions\/([^/]+)$/);
  if(execution)return response(executions.get(execution[1]) || info(execution[1],null));
  if(key.endsWith('/events') && streamBlocks.has(key.split('/')[3]))return new Response(new ReadableStream({start(controller){streamBlocks.get(key.split('/')[3]).controller=controller;},cancel(){}}));
  if(key.endsWith('/events'))return new Response('event: snapshot\ndata: '+JSON.stringify(executions.get(key.split('/')[3]))+'\n\n');
  if(key.endsWith('/history'))return response({items:[{execution_id:key.split('/')[3],message_seq:1,item_kind:'assistant',content:'History marker'}],next_cursor:null});
  if(key.endsWith('/models')||key.endsWith('/trace')||key.endsWith('/transcript')||key.endsWith('/recovery'))return response({items:[],next_cursor:null});
  if(endMode && key==='/api/executions/orphan/cancel'){
    if(endMode.cancelError){const error=endMode.cancelError;endMode.cancelError=null;if(endMode.commitCancel)executions.get('orphan').status='CANCELLING';throw new Error(error);}
    if(endMode.blockCancel)return response({code:'STORAGE_CONFLICT'},409);
    endMode.cancelAccepted=true;
    executions.get('orphan').status=endMode.keepRecovery?'RECOVERY_REQUIRED':endMode.directTerminal?'CANCELLED':'CANCELLING';
    if(endMode.directTerminal)sessions.get('a').active_execution_id=null;
    return response({execution_id:'orphan',cancelled:Boolean(endMode.directTerminal)});
  }
  if(endMode && key==='/api/executions/orphan/recover'){
    assert.ok(executions.get('orphan').status==='CANCELLING' || executions.get('orphan').status==='RECOVERY_REQUIRED' && endMode.cancelAccepted,'must prove durable cancellation before recovery');
    if(endMode.recoverError){const error=endMode.recoverError;endMode.recoverError=null;throw new Error(error);}
    if(endMode.effectError)return response({code:'TOOL_EFFECT_OUTCOME_UNKNOWN',safe_details:{operation_id:'effect'}},409);
    if(!endMode.keepCancelling)executions.get('orphan').status='CANCELLED';
    if(!endMode.keepOwner)sessions.get('a').active_execution_id=endMode.nextOwner || null;
    return response({execution_id:'orphan'},202);
  }
  if(key==='/api/executions/orphan/cancel'){
    cancelAttempts++;
    if(cancelAttempts===1)return response({code:'STORAGE_CONFLICT'},409);
    executions.set('orphan',{...executions.get('orphan'),status:'CANCELLING'});
    return response({execution_id:'orphan',cancelled:false});
  }
  if(key.endsWith('/fork')&&key.startsWith('/api/sessions/')){
    forkAttempts++;
    if(forkAttempts===1)return response({code:'STORAGE_COMMIT_UNKNOWN'},503);
    sessions.set(body.new_session_id,{...sessions.get('a'),session_id:body.new_session_id});
    return response({session_id:body.new_session_id});
  }
  throw new Error(`Unexpected request ${method} ${key}`);
};
const core=readFileSync(resolve(root,'console.js'),'utf8');
const coreURL='data:text/javascript;base64,'+Buffer.from(core).toString('base64');
const moduleURL=source=>'data:text/javascript;base64,'+Buffer.from(source).toString('base64');
const markdownURL=moduleURL(readFileSync(resolve(root,'markdown-it.js'),'utf8'));
const messageURL=moduleURL(readFileSync(resolve(root,'message.js'),'utf8').replace("'./markdown-it.js'",JSON.stringify(markdownURL)));
const source=readFileSync(resolve(root,'app.js'),'utf8').replace("'./console.js'",JSON.stringify(coreURL)).replace("'./message.js'",JSON.stringify(messageURL));
if(process.argv[3]==='unavailable') {
  hash='#session=missing&execution=old-run';
  detailResponses.set('/api/sessions/missing',()=>response({code:'AUTHORIZATION_DENIED'},404));
}
await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
// Stale callbacks without a returned action promise have no positive DOM change.
const settle=async()=>{for(let i=0;i<5;i++)await new Promise(resolve=>setTimeout(resolve,10));};
// Observe each handler without serializing later events behind it.
const select=async hash=>{location.hash=hash;await hashChanged;};
const canSend=()=>node('send').type==='submit' && !node('send').disabled;
async function until(description,ready){
  const deadline=performance.now()+5000;
  while(!ready()){
    assert.ok(performance.now()<deadline,`Timed out waiting for ${description}`);
    await new Promise(resolve=>setImmediate(resolve));
  }
}
const node=id=>nodes.get(id),tab=name=>({async click(){if(node('inspector').hidden){const opening=node('inspector-toggle').click();if(node('detail-view').value===name)return opening;}node('detail-view').value=name;return node('detail-view').onchange();}}),view=name=>all.find(element=>element.dataset.view===name);
const descendants=node=>[node,...node.children.flatMap(descendants)];
async function openOriginal(diagnostic=true){
  const draft=node('prompt').value;await node('native-mode').click();assert.equal(node('composer').hidden,true);assert.equal(node('reader-stop').parentElement,node('reader-actions'));assert.equal(node('prompt').value,draft);assert.equal(node('inspector').hidden,true);assert.equal(node('run-actions').open,false);assert.ok(node('native-mode').className.includes('active'));
  const diagnostics=descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Original HTTP diagnostics');if(diagnostic && diagnostics)await diagnostics.click();
}
async function refresh(){await node('refresh').click();}
async function detail(name,pattern){
  await tab(name).click();
  if(name==='trace' && pattern.test('Read SDK content')){const row=node('inspector-content').children.find(item=>item.className==='trace-item')?.children[0];if(row?.getAttribute('aria-expanded')!=='true')await row?.click();}
  await until(`${name} detail`,()=>pattern.test(node('inspector-content').textContent));
}
await until('initial session list',()=>node('list').children.length===2);
assert.equal(node('list').children.length,2);
if(process.argv[3]==='snapshot-tail') {
  const id='a-tail';
  executions.set(id,{...info(id,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(id,{});sessions.get('a').active_execution_id=id;
  await select('#session=a&execution=a-run');
  await until('tail watch opened',()=>Boolean(streamBlocks.get(id).controller));
  node('prompt').value='Keep local draft';node('prompt').focus();
  const reads=()=>calls.filter(call=>call.method==='GET' && call.key===`/api/executions/${id}`).length;
  const sessionReads=()=>calls.filter(call=>call.method==='GET' && call.key==='/api/sessions/a').length;
  const before=reads(),beforeSession=sessionReads();
  executions.set(id,info(id,'a'));
  const stream=streamBlocks.get(id).controller;
  stream.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(info(id,'a'))+'\n\n'));stream.close();
  await until('successful tail reads timeline',()=>sessionReads()>beforeSession);await settle();
  assert.equal(reads(),before,'authorized final SSE snapshot replaces the redundant execution GET');
  assert.equal(sessionReads(),beforeSession+1,'committed session timeline still refreshes');
  assert.equal(node('prompt').value,'Keep local draft');assert.equal(document.activeElement,node('prompt'));
  assert.equal(node('detail-turn').value,'a-run','tail does not select the observed execution');
  assert.equal(canSend(),false,'execution completion cannot release the session owner');

  const failed='a-broken';executions.set(failed,{...info(failed,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(failed,{});sessions.get('a').active_execution_id=failed;
  await until('broken watch opened',()=>Boolean(streamBlocks.get(failed).controller));
  const failures=()=>calls.filter(call=>call.method==='GET' && call.key===`/api/executions/${failed}`).length;
  const beforeFailure=failures(),old=streamBlocks.get(failed).controller;
  old.close();
  await until('transport reconnect opens new stream',()=>streamBlocks.get(failed).controller!==old);
  assert.equal(failures(),beforeFailure,'native reconnect does not poll execution state');
  const reconnected=streamBlocks.get(failed).controller,beforeTyped=failures();
  executions.set(failed,{...info(failed,'a'),status:'FAILED'});
  reconnected.enqueue(new TextEncoder().encode('event: observation_error\ndata: {"error_code":"STORAGE_NOT_FOUND","origin":"stream"}\n\n'));
  await until('observation error reads final state',()=>failures()>beforeTyped);
  assert.equal(node('prompt').value,'Keep local draft');assert.equal(node('detail-turn').value,'a-run');
  const terminalFailure='a-failed-snapshot';
  executions.set(terminalFailure,{...info(terminalFailure,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(terminalFailure,{});sessions.get('a').active_execution_id=terminalFailure;
  await until('failed snapshot watch opened',()=>Boolean(streamBlocks.get(terminalFailure).controller));
  const failureReads=()=>calls.filter(call=>call.method==='GET' && call.key===`/api/executions/${terminalFailure}`).length;
  const beforeFinalFailure=failureReads(),failedSnapshot={...info(terminalFailure,'a'),status:'FAILED'};
  executions.set(terminalFailure,failedSnapshot);
  const failedStream=streamBlocks.get(terminalFailure).controller;
  failedStream.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(failedSnapshot)+'\n\n'));failedStream.close();
  await until('failed terminal snapshot keeps metadata readback',()=>failureReads()>beforeFinalFailure);
  console.log('Successful SSE tail reuses metadata; transport/reconnect and observation errors reread authority');
  process.exit(0);
}
if(['native-model-messages','native-subagent-navigation'].includes(process.argv[3])) {
  const navigation=process.argv[3]==='native-subagent-navigation';
  turnSessions=true;turnTrace=true;
  await node('settings').click();node('settings-dialog').close();
  const id='b-current-turn',last='b-previous-turn',session=sessions.get('b');
  Object.assign(session,{active_turn_id:id,active_execution_id:'stale-execution',last_turn_no:1,revision:1});
  timelineOverrides.set('b',{items:[{turn_id:last,turn_no:1,status:'SUCCEEDED',
    conversation_committed:true,user_input:{prompt:'Earlier question',attachments:[]},items:[]}],next_cursor:'earlier-turns'});
  await select('#session=b');
  const models=()=>calls.filter(call=>call.query.models==='true');
  const event=(ordinal,kind,status,fields={})=>({turn_id:id,step_event_seq:ordinal,payload:{kind,status,scope:'root',occurred_at:`2026-01-01T00:00:0${ordinal}Z`,...fields}});
  const model=(seq,prompt)=>({turn_id:id,agent_run_seq:1,model_request_seq:seq,purpose:'agent',status:'SUCCEEDED',
    model:{},content_included:true,request:{messages:[{kind:'request',parts:[{part_kind:'user-prompt',content:prompt}]}]},
    response:{parts:[{part_kind:'text',content:'Retained model response'}]}});
  const rows=()=>descendants(node('inspector-content')).filter(item=>item.className==='trace-log-select');
  assert.equal(node('native-mode').hidden,true);
  assert.equal(node('activity-mode').textContent,'Trace');
  assert.equal(node('activity-mode').disabled,false);
  assert.equal(node('inspector-toggle').hidden,true,'Trace is the single native entry');
  for(const id of ['detail-view-picker','execution-actions','run-actions','detail-attention','recovery-controls','show-active','open-recovery'])
    assert.equal(node(id).hidden,true,`canonical session hides legacy ${id}`);
  assert.equal(node('stop-run').disabled,true);
  assert.equal(calls.filter(call=>call.query.models || call.query.trace).length,0,'opening Chat does not read diagnostics');

  const first=deferred('GET /api/sessions/b'),open=node('activity-mode').click();
  await first.requested;
  assert.equal(calls.at(-1).query.turn_id,id);assert.equal(calls.at(-1).query.trace,'true');
  first({items:[event(1,'MODEL_REQUEST','STARTED',{model_request_seq:1}),
    event(2,'TOOL_CALL','STARTED',{tool_name:'delegate_task__reader',tool_call_id:'t1',...(navigation?{delegate_call:true}:{})})],next_cursor:'more-trace'});await open;
  assert.equal(models().length,0,'opening Trace does not load model bodies');
  const timing=()=>descendants(node('inspector-content')).find(item=>item.className==='trace-bands');
  assert.match(timing().textContent,/Model.*In progress.*Tools.*In progress/s);
  assert.equal(descendants(timing()).filter(item=>item.className.startsWith('trace-band-span')).length,0);
  const next=deferred('GET /api/sessions/b'),more=node('detail-more').click();
  await next.requested;
  assert.equal(calls.at(-1).query.cursor,'more-trace');
  next({items:[event(3,'MODEL_RESPONSE','SUCCEEDED',{model_request_seq:1,duration_ns:250000000,duration_ms:250}),
    event(4,'MODEL_REQUEST','STARTED',{model_request_seq:2}),
    event(5,'TOOL_ERROR','FAILED',{tool_name:'delegate_task__reader',tool_call_id:'t1',
      error_code:'TOOL_EXECUTION_FAILED',delegate_result:{delivery:{delivered:1,requested:3},
        delivery_status:'PARTIAL_SUCCESS',business_status:{code:'review.incomplete'}}}),
    event(6,'TOOL_RESULT','SUCCEEDED',{tool_name:'delegate_task__unbound',tool_call_id:'t2',...(navigation?{child_execution_id:'forged-id'}:{})})],next_cursor:null});await more;
  assert.equal(models().length,0,'paging Trace does not load model bodies');
  assert.deepEqual(rows().map(row=>row.getAttribute('aria-label')),['Model request 1','delegate_task__reader','Model request 2','delegate_task__unbound']);
  const findClass=type=>descendants(node('inspector-content')).find(item=>item.className===type);
  const pane=()=>findClass('trace-record'),log=()=>findClass('trace-log');
  const tab=name=>descendants(pane()).find(item=>item.className==='trace-record-tab' && item.textContent===name);
  assert.equal(log().parentElement,pane().parentElement,'stream and detail are siblings');
  assert.match(node('trace-stats').textContent,/6 events.*2 model calls/s);
  assert.equal(node('session-details').hidden,true);
  assert.equal(findClass('trace-bands').textContent,'ModelTools','only observed complete phases get timing bands');
  assert.equal(descendants(findClass('trace-bands')).filter(item=>item.className.startsWith('trace-band-span')).length,2);
  assert.doesNotMatch(findClass('trace-bands').textContent,/Input/);
  assert.match(pane().textContent,/Select an event/);
  const older='b-earliest-turn',earlierButton=node('trace-earlier-turns');
  assert.equal(earlierButton.hidden,false);
  const historyPage=deferred('GET /api/sessions/b'),olderTurns=earlierButton.click();
  await historyPage.requested;
  assert.equal(calls.at(-1).query.cursor,'earlier-turns');
  assert.equal(calls.at(-1).query.trace,undefined);
  historyPage({session,timeline:{items:[{turn_id:older,turn_no:1,status:'SUCCEEDED',
    conversation_committed:true,user_input:{prompt:'Earliest question',attachments:[]},items:[]}],next_cursor:null}});
  await olderTurns;
  assert.equal(earlierButton.hidden,true);
  assert.equal(node('detail-turn').value,id);
  assert.ok(node('detail-turn').children.some(option=>option.value===older));
  assert.equal(models().length,0);
  log().scrollTop=80;node('conversation-view').scrollTop=24;
  rows()[0].onkeydown({key:'ArrowDown',preventDefault(){}});
  assert.equal(document.activeElement,rows()[1]);
  await rows()[1].click();
  assert.equal(rows()[1].getAttribute('aria-pressed'),'true');
  assert.equal(log().scrollTop,80,'row selection keeps the event scroll position');
  assert.equal(node('conversation-view').scrollTop,24,'row selection keeps the outer scroll position');
  findClass('trace-record-body').scrollTop=44;
  assert.match(pane().textContent,/delegate_task__reader.*FAILED.*Delivered1 \/ 3.*Partial success.*review\.incomplete.*tool call.*tool error/s);
  if(navigation){
    const childRequests=()=>calls.filter(call=>call.key==='/api/executions' && call.query.parent_execution_id);
    const action=()=>pane().querySelectorAll('.trace-record-link').find(node=>node.textContent==='Open subagent');
    const originalHash=location.hash;
    assert.equal(childRequests().length,0,'initial trace, paging and selecting a tool do not resolve children');
    assert.ok(action());
    await tab('Raw').click();
    assert.match(pane().textContent,/TOOL_CALL.*delegate_call.*TOOL_ERROR.*FAILED/s);
    assert.equal(childRequests().length,0);
    await tab('Summary').click();
    const late=deferred('GET /api/executions'),staleAction=action().click();
    await late.requested;
    assert.equal(childRequests().at(-1).query.parent_execution_id,id);
    await rows()[3].click();
    assert.equal(action(),undefined,'ordinary lookalike and injected child ID have no action');
    await rows()[1].click();
    late({items:[],next_cursor:'stale-next'});await staleAction;
    assert.equal(childRequests().length,1,'leaving and reselecting the row invalidates the old request');
    assert.equal(location.hash,originalHash);

    const exact={execution_id:'child-exact',lineage_kind:'SUBAGENT',parent_execution_id:id,
      root_execution_id:id,parent_invocation_id:'t1'};
    const wrong=[
      {...exact,execution_id:'wrong-parent',parent_execution_id:'another-turn'},
      {...exact,execution_id:'wrong-root',root_execution_id:'another-root'},
      {...exact,execution_id:'wrong-call',parent_invocation_id:'t2'},
      {...exact,execution_id:'wrong-kind',lineage_kind:'RUN'},
    ];
    detailResponses.set('/api/executions',()=>({items:wrong,next_cursor:null}));
    await action().click();
    assert.equal(location.hash,originalHash);
    assert.match(pane().textContent,/No accessible subagent execution/);
    assert.match(pane().textContent,/FAILED.*Partial success.*review\.incomplete/s);

    detailResponses.set('/api/executions',url=>url.searchParams.has('cursor')
      ? {items:[{...exact,execution_id:'ambiguous-child'}],next_cursor:null}
      : {items:[exact],next_cursor:'conflicting-next'});
    await action().click();
    assert.equal(location.hash,originalHash);
    assert.match(pane().textContent,/Could not open the subagent/);

    detailResponses.set('/api/executions',url=>{
      if(!url.searchParams.has('cursor'))return {items:[],next_cursor:'sparse-next'};
      assert.equal(url.searchParams.get('cursor'),'sparse-next');
      return {items:[...wrong,exact],next_cursor:null};
    });
    const before=childRequests().length;
    await action().click();await hashChanged;
    assert.equal(childRequests().length-before,2,'empty page continues using its cursor');
    assert.equal(new URLSearchParams(location.hash.slice(1)).get('execution'),exact.execution_id);
    assert.equal(new URLSearchParams(location.hash.slice(1)).get('view'),'executions');
    assert.equal(calls.filter(call=>call.key==='/api/executions/forged-id').length,0);
    console.log('Native delegation navigation is click-only, exact, paged and stale-safe');
    process.exit(0);
  }
  assert.equal(pane().querySelectorAll('.trace-record-link').length,0,'summary does not imply child navigation');
  await rows()[3].click();
  assert.doesNotMatch(pane().textContent,/Delivered|Partial success|review\.incomplete/,'a name alone must not add delegation details');
  await rows()[1].click();
  await tab('Raw').click();
  assert.match(pane().textContent,/TOOL_CALL.*TOOL_ERROR/s);
  assert.equal(findClass('trace-record-body').scrollTop,44,'tab switch keeps detail scroll position');
  assert.equal(models().length,0,'opening a tool event does not read a model body');

  const body=deferred('GET /api/sessions/b'),openBody=rows()[0].click();
  await body.requested;
  assert.equal(models().at(-1).query.turn_id,id);
  assert.equal(models().at(-1).query.model_request_seq,'1');
  assert.equal(models().at(-1).query.include_content,'true');
  assert.equal(log().scrollTop,80);
  log().scrollTop=147;findClass('trace-record-body').scrollTop=57;
  body({items:[model(1,'Retained SDK prompt')],next_cursor:null});await openBody;
  assert.match(pane().textContent,/Model input.*Model response.*Retained model response/s);
  assert.equal(log().scrollTop,147,'late model read restores latest scroll, not the click position');
  assert.equal(findClass('trace-record-body').scrollTop,57);
  await tab('Preview').click();
  assert.match(pane().textContent,/Retained SDK prompt.*Retained model response/s);
  assert.doesNotMatch(log().textContent,/Retained SDK prompt/);
  await tab('Raw').click();
  assert.match(pane().textContent,/MODEL_REQUEST.*MODEL_RESPONSE/s);
  assert.doesNotMatch(pane().textContent,/Retained SDK prompt/);
  assert.match(pane().textContent,/Recorded Trace events, not outbound HTTP/);
  const ordered=['Framing first','System second','Instructions third','<system>Mid-turn</system>'];
  const wireBody=JSON.stringify({messages:ordered.map((content,index)=>({role:index<3?'system':'user',content}))});
  const matching={...model(1,'SDK only'),client_requests_included:true,client_requests:[{api:'openai-chat-completions',
    body:Buffer.from(wireBody).toString('base64'),body_encoding:'base64'}]};
  const wireCalls=()=>models().filter(call=>call.query.include_client_requests==='true');
  assert.equal(wireCalls().length,0,'ordinary Trace does not read HTTP before explicit selection');
  const wireReply=deferred('GET /api/sessions/b'),openingWire=tab('Original HTTP').click();
  await wireReply.requested;
  assert.equal(wireCalls().length,1);
  assert.equal(wireCalls()[0].query.turn_id,id);assert.equal(wireCalls()[0].query.model_request_seq,'1');
  assert.equal(wireCalls()[0].query.include_content,undefined);
  wireReply({items:[{...matching,turn_id:'other-turn'},{...matching,model_request_seq:2},matching]});
  await openingWire;
  assert.deepEqual(descendants(pane()).filter(item=>item.className==='native-text').map(item=>item.textContent),ordered);
  assert.doesNotMatch(pane().textContent,/SDK only/);
  await tab('Raw').click();await tab('Original HTTP').click();
  assert.equal(wireCalls().length,1,'the selected request remains cached within its Trace panel');
  await tab('Raw').click();
  assert.equal(rows()[0].getAttribute('aria-pressed'),'true');
  assert.doesNotMatch(node('inspector-content').textContent,/Original HTTP diagnostics|Open subagent/);

  const staleBody=deferred('GET /api/sessions/b'),loading=rows()[2].click();
  await staleBody.requested;
  await node('inspector-close').click();
  staleBody({items:[model(2,'Obsolete prompt')],next_cursor:null});await loading;
  assert.ok(node('chat-mode').className.includes('active'));
  assert.equal(node('inspector').hidden,true);
  assert.doesNotMatch(node('inspector-content').textContent,/Obsolete prompt/);

  const reopenPage=deferred('GET /api/sessions/b'),reopen=node('activity-mode').click();await reopenPage.requested;
  reopenPage({items:[],next_cursor:null});await reopen;
  assert.match(timing().textContent,/Model.*No timing captured.*Tools.*No timing captured/s);
  log().scrollTop=55;node('conversation-view').scrollTop=33;
  node('detail-turn').value=last;
  const priorPage=deferred('GET /api/sessions/b'),prior=node('detail-turn').onchange();await priorPage.requested;
  assert.equal(calls.at(-1).query.turn_id,last);
  const tied='2026-01-01T00:00:10.000Z';
  priorPage({items:[
    event(1,'MODEL_REQUEST','STARTED',{model_request_seq:3,occurred_at:tied}),
    event(2,'MODEL_RESPONSE','SUCCEEDED',{model_request_seq:3,occurred_at:tied,duration_ns:255000000,duration_ms:255}),
    event(3,'TOOL_RESULT','SUCCEEDED',{tool_name:'Measured without start or ID',occurred_at:tied,duration_ns:42000000,duration_ms:42}),
    event(4,'TOOL_RESULT','SUCCEEDED',{tool_name:'No measurement',occurred_at:tied}),
  ],next_cursor:null});await prior;
  assert.equal(log().scrollTop,0,'changing turns starts the new event log at the top');
  assert.equal(node('conversation-view').scrollTop,0);
  const tiedSpans=descendants(timing()).filter(item=>item.className.startsWith('trace-band-span'));
  assert.equal(tiedSpans.length,2,'recorded terminal timing renders despite tied timestamps or missing start/ID');
  assert.match(tiedSpans[0].title,/255.000 ms/);
  assert.match(tiedSpans[1].title,/Measured without start or ID.*42.000 ms/);
  assert.equal(tiedSpans[0].style.width,'100%');
  assert.equal(tiedSpans[0].getAttribute('style') ?? null,null,'do not set an inline style attribute under CSP');
  const missingPage=deferred('GET /api/sessions/b'),missing=rows().find(row=>row.getAttribute('aria-label')==='Model request 3').click();await missingPage.requested;
  assert.equal(models().at(-1).query.turn_id,last);assert.equal(models().at(-1).query.model_request_seq,'3');
  missingPage({items:[],next_cursor:null});await missing;
  await tab('Preview').click();
  assert.match(pane().textContent,/No model messages were captured for this request/);
  const unavailableWire=deferred('GET /api/sessions/b'),openUnavailable=tab('Original HTTP').click();
  await unavailableWire.requested;assert.equal(wireCalls().at(-1).query.turn_id,last);
  unavailableWire({items:[{...matching,turn_id:last,model_request_seq:3,client_requests:[{body:null,record_http_bodies:false}]}]});
  await openUnavailable;
  assert.match(pane().textContent,/HTTP body recording is disabled/);
  assert.doesNotMatch(pane().textContent,/Framing first|SDK only/);
  const input=rows().find(row=>row.getAttribute('aria-label')==='User input');
  await input.click();
  assert.match(pane().textContent,/Source: admitted user input.*Earlier question/s);
  assert.equal(calls.filter(call=>call.key.startsWith('/api/executions/')).length,0);
  console.log('Native Trace groups captured records and reads one authorized model body only on selection');
  process.exit(0);
}
if(process.argv[3]==='native-stop') {
  turnSessions=true;await node('settings').click();node('settings-dialog').close();
  const id='b-native-stop',session=sessions.get('b');
  Object.assign(session,{active_turn_id:id,active_execution_id:'stale-execution',last_turn_no:0,revision:1});
  const row={turn_id:id,turn_no:1,status:'STARTED',conversation_committed:false,
    user_input:{prompt:'Read files',attachments:[]},items:[]};
  timelineOverrides.set('b',{items:[row],next_cursor:null});
  await select('#session=b');
  const watch=sessionSources.at(-1),emitTurn=frame=>watch.listeners.get('turn')({data:JSON.stringify(frame)});
  emitTurn({type:'snapshot',session});
  await until('active stop button',()=>node('send').textContent==='Stop' && !node('send').disabled);
  assert.equal(node('current-status').textContent,'Turn in progress');
  const stopResponse=deferred('POST /api/sessions/b/cancel'),stop=node('send').click();
  await stopResponse.requested;
  assert.equal(node('send').disabled,true);
  stopResponse({accepted:true});await stop;
  const stoppingRead=deferred('GET /api/sessions/b');
  emitTurn({type:'gap',phase:'cancelling',turn_id:id});
  await stoppingRead.requested;
  stoppingRead({...row,status:'CANCELLING',can_recover:false});
  await until('confirmed cancellation updates the button',()=>node('send').textContent==='Stopping…');
  assert.equal(node('send').disabled,true);
  emitTurn({type:'terminal',turn_id:id,turn_no:1,revision:2,generation:1,state:'cancelled',
    prompt:'Read files',items:[]});
  await until('terminal Stop frees the composer',()=>node('send').textContent==='Send ↑' && !node('send').disabled);
  assert.equal(node('current-status').hidden,true,'old execution ID does not report occupancy');
  const listItem=descendants(node('list')).find(item=>item.dataset.listKey==='sessions:b');
  assert.doesNotMatch(listItem.textContent,/Running/,'legacy owner does not mark a canonical session as running');
  assert.equal(calls.filter(call=>call.key.startsWith('/api/executions')).length,0);
  console.log('Native Stop displays cancelling until terminal and ignores stale legacy ownership');
  process.exit(0);
}
if(process.argv[3]==='session-published-turn') {
  await select('#session=a&execution=a-run');
  await until('session ready',()=>!node('send').disabled);
  const source=sessionSources.at(-1);
  const reads=()=>calls.filter(call=>call.method==='GET' && call.key==='/api/sessions/a').length;
  const activate=async id=>{
    executions.set(id,{...info(id,'a'),status:'STARTED',terminal_at:null});
    streamBlocks.set(id,{});
    sessions.get('a').active_execution_id=id;source.snapshot();
    await until('local observer attached',()=>streamBlocks.get(id).controller && node('send').disabled);
    await settle();
  };
  const complete=(id,seq)=>{
    const turn={...timeline('a').items[0],execution_id:id,created_at:`2026-01-0${seq}T00:00:00Z`,
      user_input:`Question ${id}`,items:[{item_kind:'assistant',content:`Canonical ${id}`}]};
    source.listeners.get('session_turn')({data:JSON.stringify({turn,revision:sessions.get('a').revision+1})});
  };
  await activate('a-first');
  const before=reads();
  complete('a-first',2);
  assert.equal(node('send').type,'button','a published turn cannot release the session');
  source.execution('a-first','snapshot',info('a-first','a'));
  sessions.get('a').active_execution_id=null;sessions.get('a').revision++;source.snapshot();
  await until('session released',()=>!node('send').disabled);
  await settle();assert.equal(reads(),before,'normal local completion has no History readback');
  assert.equal(node('conversation').textContent.split('Canonical a-first').length,2);

  await activate('a-next');
  const nextReads=reads();
  complete('a-first',2);
  await settle();
  assert.equal(reads(),nextReads,'late duplicate cannot refresh the newer execution');
  assert.equal(node('send').type,'button');
  assert.equal(node('conversation').textContent.split('Canonical a-first').length,2);
  await node('send').click();
  assert.ok(calls.some(call=>call.method==='POST' && call.key==='/api/executions/a-next/cancel'));

  const reader='a-reader', modelPath=`/api/executions/${reader}/models`;
  await activate(reader);
  await select('#session=a&execution='+reader);
  await openOriginal(false);
  await until('initial Original read',()=>calls.some(call=>call.key===modelPath));
  await settle();
  const readerReads=reads();
  detailResponses.set(modelPath,{items:[{
    execution_id:reader,agent_run_seq:1,model_request_seq:1,status:'SUCCEEDED',model:{},
    content_included:true,request:{messages:[]},response:{parts:[{part_kind:'text',content:'Final Original'}]},
  }],next_cursor:null});
  complete(reader,3);
  source.execution(reader,'snapshot',info(reader,'a'));
  await until('visible Original loads the final request',()=>node('conversation').textContent.includes('Final Original'));
  sessions.get('a').active_execution_id=null;sessions.get('a').revision++;source.snapshot();
  await settle();
  assert.equal(reads(),readerReads,'refreshing visible Original does not reread Chat History');

  // From Original, open a native conversation and exercise its actual Chat
  // click with the ordinary session watch installed. It has no legacy
  // execution process map: native previews and history own the Chat DOM.
  turnSessions=true;await node('settings').click();node('settings-dialog').close();
  const ordinaryTurn='b-native-turn';
  const ordinarySession=sessions.get('b');
  Object.assign(ordinarySession,{active_turn_id:ordinaryTurn,last_turn_no:0,revision:1});
  timelineOverrides.set('b',{items:[{
    turn_id:ordinaryTurn,turn_no:1,status:'STARTED',conversation_committed:false,
    user_input:{prompt:'Native question',attachments:[]},items:[],
  }],next_cursor:null});
  const beforeNative=calls.length;
  await select('#session=b');
  const ordinaryWatch=sessionSources.at(-1);
  assert.notEqual(ordinaryWatch,source);
  assert.equal(ordinaryWatch.id,'b');
  const emitTurn=frame=>ordinaryWatch.listeners.get('turn')({data:JSON.stringify(frame)});
  emitTurn({type:'snapshot',session:{...ordinarySession,metadata:{title:'SSE title'},cwd:'fixture'}});
  assert.equal(node('conversation-title').textContent,'SSE title');
  assert.equal(node('conversation-meta').textContent,'fixture');
  assert.match(node('conversation').textContent,/Native question.*Live preview is incomplete/s);
  const live={turn_id:ordinaryTurn,generation:1,model_key:'model:1:1',attempt:1};
  emitTurn({type:'delta',...live,delta_kind:'thinking',part_index:0,text:'Stale thought'});
  emitTurn({type:'preview_reset',...live});
  await node('chat-mode').click();
  const nativeThought=()=>descendants(node('conversation')).find(card=>card.tagName==='DETAILS' && card.body?.textContent.startsWith('Native thought'));
  emitTurn({type:'progress',...live,item:{kind:'model',key:live.model_key,status:'RUNNING'}});
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'thinking',part_index:0,text:'Native thought'});
  assert.doesNotMatch(node('conversation').textContent,/Model request|STARTED/);
  const liveThought=nativeThought();
  assert.equal(Boolean(liveThought.open),false);
  assert.ok(liveThought.className.split(' ').includes('process-running'));
  liveThought.open=true;
  emitTurn({type:'thinking_completed',...live,part_index:0,duration_ms:421});
  assert.ok(liveThought.className.split(' ').includes('process-running'),'discard timing from a superseded attempt');
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'thinking',part_index:1,text:'Second thought'});
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'thinking',part_index:0,text:' continues'});
  const thoughtCards=()=>descendants(node('conversation')).filter(card=>card.tagName==='DETAILS' && card.body?.textContent.includes('thought'));
  await until('interleaved Thinking part updated in place',()=>liveThought.body.textContent==='Native thought continues');
  assert.deepEqual(thoughtCards().map(card=>card.body.textContent),['Native thought continues','Second thought']);
  assert.equal(thoughtCards()[0],liveThought);
  assert.equal(liveThought.open,true);
  assert.ok(liveThought.className.split(' ').includes('process-running'),'an interleaved part does not complete the first one');
  emitTurn({type:'thinking_completed',...live,attempt:2,part_index:0,duration_ms:15});
  assert.equal(liveThought.className.split(' ').includes('process-running'),false);
  assert.equal(liveThought.elapsedNode.textContent,'15 ms');
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'text',part_index:2,text:'**Native preview'});
  const liveAnswer=()=>descendants(node('conversation')).find(item=>item.className==='markdown' && item.textContent.includes('Native preview'));
  const answerBody=liveAnswer();
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'text',part_index:2,text:'** <img src=x>'});
  await until('live assistant Markdown is painted',()=>answerBody.innerHTML.includes('<strong>Native preview</strong>'));
  assert.equal(liveAnswer(),answerBody);
  assert.match(answerBody.innerHTML,/&lt;img src=x&gt;/);
  assert.doesNotMatch(answerBody.innerHTML,/<img/);
  assert.equal(nativeThought(),liveThought);
  assert.equal(liveThought.open,true);
  assert.equal(node('composer').hidden,false);
  assert.match(node('conversation').textContent,/Native question.*Thinking.*Native thought.*Native preview/s);
  assert.match(node('conversation').textContent,/Native preview.*Live preview is incomplete/s,'a resumed suffix is not a complete preview');
  assert.doesNotMatch(node('conversation').textContent,/Stale thought/);
  assert.equal(node('send').type,'button');
  assert.equal(node('send').textContent,'Stop');
  assert.equal(node('send').disabled,false);
  const stopResponse=deferred('POST /api/sessions/b/cancel'),stop=node('send').click();
  await stopResponse.requested;
  assert.equal(canSend(),false);
  stopResponse({accepted:false});await stop;
  assert.equal(node('send').textContent,'Stop');
  assert.equal(node('send').disabled,false);
  assert.match(node('notice').textContent,/Stop not confirmed/);
  const pendingTool={kind:'tool',key:'tool:pending',tool_name:'pending_tool',status:'RUNNING'};
  emitTurn({type:'tool',...live,item:pendingTool});
  assert.match(node('conversation').textContent,/pending_tool.*In progress/s);
  assert.ok(thoughtCards()[1].className.split(' ').includes('process-running'));
  const readsBeforeDisconnect=calls.length;
  ordinaryWatch.onerror();
  assert.equal(calls.length,readsBeforeDisconnect,'preserving the prefix does not fetch');
  assert.equal(liveAnswer(),answerBody);
  assert.equal(nativeThought(),liveThought);
  assert.equal(liveThought.open,true);
  assert.equal(liveThought.elapsedNode.textContent,'15 ms');
  assert.ok(!thoughtCards()[1].className.split(' ').includes('process-running'));
  assert.match(node('conversation').textContent,/pending_tool.*Outcome unconfirmed.*Live preview is incomplete/s);
  emitTurn({type:'delta',...live,attempt:2,delta_kind:'text',part_index:2,text:'disconnected suffix'});
  emitTurn({type:'tool',...live,item:{...pendingTool,status:'SUCCEEDED'}});
  assert.doesNotMatch(node('conversation').textContent,/disconnected suffix|Completed/);

  emitTurn({type:'terminal',turn_id:ordinaryTurn,turn_no:1,revision:2,generation:1,state:'succeeded',
    prompt:'Native question',items:[{item_kind:'thinking',content:'Native thought continues',elapsed_ms:15}, {item_kind:'assistant',content:'Native finished'}]});
  assert.match(node('conversation').textContent,/Native question.*Thinking.*Native thought.*Native finished/s);
  assert.equal(nativeThought().open,true);
  assert.equal(nativeThought().elapsedNode.textContent,'15 ms');
  assert.equal(node('conversation').textContent.split('Native thought').length,2);
  assert.doesNotMatch(node('conversation').textContent,/Native preview|pending_tool|Live preview is incomplete/);
  emitTurn({type:'snapshot',session:{...ordinarySession,active_turn_id:null,last_turn_no:1,revision:2}});
  node('prompt').value='Next native question';
  const messages='/api/sessions/b/messages';
  detailResponses.set(messages,new Response('write ECONNRESET',{status:502,headers:{'Content-Type':'text/plain'}}));
  await node('composer').requestSubmit();
  const resetRequest=calls.filter(call=>call.method==='POST' && call.key===messages).at(-1);
  detailResponses.delete(messages);
  assert.match(node('notice').textContent,/Connection reset.*ECONNRESET.*HTTP 502/s);
  assert.doesNotMatch(node('notice').textContent,/Unexpected token/);
  assert.equal(node('prompt').value,'Next native question');
  const nextNative=deferred('POST '+messages),sendNative=node('composer').requestSubmit();
  await nextNative.requested;
  const sentNative=calls.filter(call=>call.key==='/api/sessions/b/messages').at(-1);
  assert.match(sentNative.body.request_id,/^[A-Za-z0-9_-]{12}$/);
  assert.equal(sentNative.body.request_id,resetRequest.body.request_id,'retry preserves uncertain request identity');
  nextNative({turn_id:'b-next-turn'});await sendNative;
  assert.match(node('conversation').textContent,/Next native question/);
  assert.doesNotMatch(node('conversation').textContent,/Live preview is incomplete/,'local POST receipt is not an attached preview');
  const beforeAdmission=calls.length;
  emitTurn({type:'admitted',turn_id:'b-next-turn',turn_no:2,revision:3,generation:1,prompt:'Next native question'});
  emitTurn({type:'delta',turn_id:'b-next-turn',generation:1,model_key:'model:1:1',attempt:1,
    delta_kind:'text',part_index:0,text:'Fresh full stream'});
  assert.match(node('conversation').textContent,/Fresh full stream/);
  assert.doesNotMatch(node('conversation').textContent,/Live preview is incomplete/);
  assert.equal(calls.length,beforeAdmission,'admission and preview frames add no request');
  assert.equal(node('recover-turn'),undefined);
  const stopped={type:'gap',phase:'producer_stopped',turn_id:'b-next-turn',generation:1};
  const recoverRead=deferred('GET /api/sessions/b');
  emitTurn(stopped);
  await recoverRead.requested;
  recoverRead({turn_id:'b-next-turn',turn_no:2,status:'RECOVERY_REQUIRED',can_recover:true,recovery_generation:1,
    user_input:{prompt:'Next native question',attachments:[]},conversation_committed:false,items:[]});
  await until('the same button switches to Continue',()=>node('send').textContent==='Continue');
  const requestCount=calls.length;
  emitTurn(stopped);
  assert.equal(calls.length,requestCount,'a duplicate stopped notice does not read again');
  globalThis.confirm=()=>{throw new Error('turn recovery should not open a prompt');};
  const blocked=deferred('POST /api/sessions/b/recover'),continuing=node('send').click();
  await blocked.requested;
  assert.equal(calls.at(-1).body.mode,undefined,'one click delegates recovery to the server');
  blocked({code:'STORAGE_RECOVERY_REQUIRED',safe_details:{reason:'checkpoint_policy_changed'}},503);
  await continuing;
  assert.equal(node('send').textContent,'Continue');
  assert.equal(calls.length,requestCount+1,'a failed request does not make the browser send another one');
  assert.match(node('notice').textContent,/STORAGE_RECOVERY_REQUIRED/);
  emitTurn({type:'admitted',turn_id:'b-next-turn',turn_no:2,revision:3,generation:3,prompt:'Next native question'});
  assert.equal(node('send').textContent,'Stop');
  const secondRecoverRead=deferred('GET /api/sessions/b');
  emitTurn({...stopped,generation:3});await secondRecoverRead.requested;
  secondRecoverRead({turn_id:'b-next-turn',turn_no:2,status:'RECOVERY_REQUIRED',can_recover:true,recovery_generation:3,
    user_input:{prompt:'Next native question',attachments:[]},conversation_committed:false,items:[]});
  await until('new recovery generation',()=>node('send').textContent==='Continue');
  const recoverResponse=deferred('POST /api/sessions/b/recover'),recover=node('send').click();
  await recoverResponse.requested;
  assert.equal(calls.filter(call=>call.key==='/api/sessions/b/recover').at(-1).body.mode,undefined);
  assert.equal(canSend(),false);
  recoverResponse({accepted:true});await recover;
  globalThis.confirm=()=>true;
  emitTurn({type:'admitted',turn_id:'b-next-turn',turn_no:2,revision:3,generation:4,prompt:'Next native question'});
  assert.equal(node('send').textContent,'Stop');
  emitTurn({type:'terminal',turn_id:'b-next-turn',turn_no:2,revision:4,generation:4,state:'succeeded',
    prompt:'Next native question',items:[{item_kind:'structured_output',content:{count:2}}]});
  assert.match(node('conversation').textContent,/Structured output.*"count": 2/s);
  assert.equal(node('conversation').textContent.split('Structured output').length,2);
  const gapRead=deferred('GET /api/sessions/b');
  emitTurn({type:'gap'});
  await gapRead.requested;
  gapRead({session:{...ordinarySession,metadata:{title:'Gap title'},cwd:'next',
    active_turn_id:null,last_turn_no:2,revision:5},timeline:{items:[],next_cursor:null}});
  await until('gap metadata refreshes the open header',()=>node('conversation-title').textContent==='Gap title');
  assert.equal(node('conversation-meta').textContent,'next');
  // Catch up only two pages automatically; a later live terminal must not
  // erase a missing older range or force existing articles to be recreated.
  const existingTurn=node('conversation').children.find(row=>row.dataset.turn===ordinaryTurn);
  const gapTurns=(start,end)=>Array.from({length:end-start+1},(_,i)=>{
    const turn_no=start+i;
    return {turn_id:`missed-${turn_no}`,turn_no,status:'SUCCEEDED',conversation_committed:true,
      user_input:{prompt:`Missed ${turn_no}`,attachments:[]},items:[]};
  });
  const gapCalls=calls.length,readGap=deferred('GET /api/sessions/b');
  emitTurn({type:'terminal',turn_id:'missed-123',turn_no:123,revision:126,generation:1,state:'succeeded',prompt:'Live 123',items:[]});
  await readGap.requested;
  detailResponses.set('/api/sessions/b',url=>{
    const cursor=url.searchParams.get('cursor');
    const timeline=cursor==='before-73'?{items:gapTurns(23,72),next_cursor:'before-23'}
      :cursor==='before-23'?{items:gapTurns(3,22),next_cursor:null}
      :{items:gapTurns(73,122),next_cursor:'before-73'};
    return {session:{...ordinarySession,active_turn_id:null,last_turn_no:122,revision:125},timeline};
  });
  readGap({session:{...ordinarySession,active_turn_id:null,last_turn_no:122,revision:125},
    timeline:{items:gapTurns(73,122),next_cursor:'before-73'}});
  await until('two bounded pages are installed',()=>node('conversation').textContent.includes('Missed 23'));
  assert.equal(calls.slice(gapCalls).filter(call=>call.key==='/api/sessions/b').length,2);
  assert.equal(node('conversation').children.find(row=>row.dataset.turn===ordinaryTurn),existingTurn,'old saved nodes survive catch-up');
  assert.match(node('conversation').textContent,/Live 123/);
  assert.doesNotMatch(node('conversation').textContent,/Missed 22\b/);
  assert.equal(node('turns-more').hidden,false);
  await node('turns-more').click();
  assert.match(node('conversation').textContent,/Missed 22\b/);
  assert.deepEqual(node('conversation').children.filter(row=>row.dataset.turn).slice(0,3).map(row=>row.dataset.turn),
    [ordinaryTurn,'b-next-turn','missed-3']);
  assert.equal(calls.at(-1).query.cursor,'before-23');
  assert.equal(node('turns-more').hidden,true);

  assert.equal(calls.slice(beforeNative).filter(call=>call.key.startsWith('/api/executions/')).length,0);
  process.exit(0);
}
if(process.argv[3]==='session-open-active') {
  const active='a-hydrating',pendingTurn={...timeline('a').items[0],execution_id:active,status:'STARTED',
    user_input:'Question from the other tab',conversation_committed:false,items:[]};
  const reads=()=>calls.filter(call=>call.method==='GET' && call.key==='/api/sessions/a').length;
  const earlier=timeline('a'),prior=reads(),openingRead=deferred('GET /api/sessions/a');
  const base={...sessions.get('a')},opening=select('#session=a');
  await openingRead.requested;
  executions.set(active,{...info(active,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(active,{});
  timelineOverrides.set('a',{...earlier,items:[...earlier.items,pendingTurn]});
  // A pending owner is observable without changing the persisted session revision.
  sessions.get('a').active_execution_id=active;
  await until('same-revision pending SSE owner',()=>sessionSources.at(-1)?.id==='a');
  await settle();
  openingRead({session:base,timeline:earlier});
  await opening;
  await until('other tab user input loads before terminal',()=>node('conversation').textContent.includes(pendingTurn.user_input));
  assert.equal(reads(),prior+2,'one catch-up read after the stale opening page');
  const source=sessionSources.at(-1);
  source.onerror();source.snapshot();source.snapshot();await settle();
  assert.equal(reads(),prior+2,'a reconnect with the active turn already loaded does not duplicate requests');
  timelineOverrides.set('a',{...earlier,items:[...earlier.items,{...pendingTurn,status:'SUCCEEDED',
    conversation_committed:true,items:[{item_kind:'assistant',content:'Answer to the other tab'}]}]});
  executions.set(active,info(active,'a'));
  sessions.get('a').active_execution_id=null;sessions.get('a').revision++;
  const stream=streamBlocks.get(active).controller;
  stream.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(info(active,'a'))+'\n\n'));stream.close();
  await until('committed turn replaces pending projection',()=>node('conversation').textContent.includes('Answer to the other tab'));
  await refresh();
  assert.equal(node('conversation').textContent.split(pendingTurn.user_input).length,2,'one user message after terminal and explicit refresh');
  const finishing='a-finishing',catchup=deferred('GET /api/sessions/a');
  const priorTurns=timelineOverrides.get('a'),answer='A quickly committed remote answer';
  executions.set(finishing,{...info(finishing,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(finishing,{});
  sessions.get('a').active_execution_id=finishing;source.snapshot();
  await catchup.requested;
  await until('execution stream opened before History catches up',()=>streamBlocks.get(finishing).controller);
  const emit=(event_type,payload)=>streamBlocks.get(finishing).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:finishing,depth:0,event:{event_type,payload}}})+'\n\n'));
  const tool={kind:'tool',key:'tool:one',tool_name:'remote_tool',status:'RUNNING'};
  const emitTool=()=>streamBlocks.get(finishing).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'process',item:tool})+'\n\n'));
  emit('ASSISTANT_TEXT_DELTA',{text:answer});emitTool();
  await until('in-flight answer and process before committed history',()=>node('conversation').textContent.includes(answer) && node('conversation').textContent.includes('remote_tool'));
  const committed={...pendingTurn,execution_id:finishing,user_input:'Another remote question',status:'SUCCEEDED',conversation_committed:true,
    process:[{...tool,status:'SUCCEEDED'}],items:[{item_kind:'assistant',content:answer}]};
  catchup({session:{...sessions.get('a')},timeline:{...priorTurns,items:[...priorTurns.items,committed]}});
  await until('exact committed row loaded without waiting for stream tail',()=>node('conversation').textContent.includes(committed.user_input));
  const assertNoDuplicate=()=>{
    assert.equal(node('conversation').textContent.split(answer).length,2);
    assert.equal(node('conversation').textContent.split('remote_tool').length,2);
  };
  assertNoDuplicate();
  emit('ASSISTANT_TEXT_DELTA',{text:answer});emitTool();
  await settle();
  assertNoDuplicate();
  const reopenRead=deferred('GET /api/sessions/a'),reopening=select('#session=a&execution='+finishing);
  await reopenRead.requested;
  emit('ASSISTANT_TEXT_DELTA',{text:answer});emitTool();
  await settle();
  assertNoDuplicate();
  reopenRead({session:{...sessions.get('a')},timeline:{...priorTurns,items:[...priorTurns.items,committed]}});
  await reopening;
  assertNoDuplicate();

  process.exit(0);
}
if(process.argv[3]==='session-sync') {
  await select('#session=a&execution=a-run');
  await until('session initial snapshot',()=>canSend());
  let first=sessionSources.at(-1);
  node('prompt').value='My private draft';node('planning').checked=true;node('thinking').value='3';
  node('prompt').focus();
  executions.set('a-live',{...info('a-live','a'),status:'STARTED',terminal_at:null});
  streamBlocks.set('a-live',{});
  sessions.get('a').active_execution_id='a-live';
  await until('other client admission',()=>!canSend() && node('current-status').textContent.includes('occupied'));
  assert.equal(node('prompt').disabled,false);assert.equal(node('planning').disabled,false);assert.equal(node('thinking').disabled,false);
  assert.equal(node('prompt').value,'My private draft');assert.equal(node('planning').checked,true);assert.equal(node('thinking').value,'3');
  assert.equal(document.activeElement,node('prompt'));
  assert.equal(node('detail-turn').value,'a-run','a remote start cannot select another history turn');
  await settle();
  const before=calls.length;
  first.snapshot();first.snapshot();await settle();
  assert.equal(calls.length,before,'duplicate session frames do not trigger reads');
  const posts=calls.filter(call=>call.method==='POST').length;
  await node('composer').requestSubmit();
  assert.equal(calls.filter(call=>call.method==='POST').length,posts,'keyboard/programmatic submit obeys authoritative occupancy');
  detailResponses.set('/api/sessions/a',{session:{...sessions.get('a'),active_execution_id:null},timeline:timeline('a')});
  await refresh();
  assert.equal(canSend(),false,'HTTP metadata cannot release the SSE owner');
  detailResponses.delete('/api/sessions/a');
  first=sessionSources.at(-1);
  executions.set('a-live',{...info('a-live','a')});
  const releasedPage=timeline('a');
  timelineOverrides.set('a',{...releasedPage,items:[...releasedPage.items,{...releasedPage.items[0],execution_id:'a-live',user_input:'Released turn'}]});
  sessions.get('a').active_execution_id=null;
  await until('authoritative release',()=>canSend());
  await until('exact released turn hydrates',()=>node('conversation').textContent.includes('Released turn'));
  assert.equal(node('prompt').value,'My private draft');
  first.onerror();assert.equal(node('send').disabled,true);
  assert.equal(node('prompt').disabled,false);
  first.snapshot();assert.equal(node('send').disabled,false);

  const historyReads=()=>calls.filter(call=>call.method==='GET' && call.key==='/api/sessions/a').length;
  const priorReads=historyReads();
  const oldTimeline=timeline('a');
  timelineOverrides.set('a',{...oldTimeline,items:[...oldTimeline.items,{...oldTimeline.items[0],execution_id:'a-coalesced',user_input:'Fast remote turn'}]});
  sessions.get('a').revision+=2;
  await until('coalesced idle turn appears',()=>node('conversation').textContent.includes('Fast remote turn'));
  assert.equal(historyReads(),priorReads+1,'changed idle revision performs one timeline read');
  assert.equal(node('detail-turn').value,'a-run');assert.equal(node('prompt').value,'My private draft');
  assert.equal(node('planning').checked,true);assert.equal(node('thinking').value,'3');assert.equal(document.activeElement,node('prompt'));
  const afterFast=calls.length;
  first.snapshot();first.snapshot();await settle();assert.equal(calls.length,afterFast,'same revision has no read cost');
  first.onmessage({data:JSON.stringify({status:'OPEN',active_execution_id:null,revision:0})});
  await settle();assert.equal(calls.length,afterFast,'stale revisions do not refresh history');
  first.onerror();sessions.get('a').revision+=2;
  await settle();assert.equal(historyReads(),priorReads+2,'reconnect snapshot catches an idle turn missed while disconnected');

  // The remote turn can commit before our first execution GET finishes.
  for(const stale of [false,true]){
    const quick=`a-released-before-observation-${stale}`,late=deferred(`GET /api/executions/${quick}`);
    const beforeReleaseReads=historyReads(),answer=`Committed before observation ${stale}`;
    sessions.get('a').active_execution_id=quick;
    await late.requested;
    assert.equal(canSend(),false);
    const quickTimeline=timeline('a');
    timelineOverrides.set('a',{...quickTimeline,items:[...quickTimeline.items,{...quickTimeline.items[0],execution_id:quick,user_input:answer}]});
    sessions.get('a').active_execution_id=null;sessions.get('a').revision++;
    await until('remote release enables sending',()=>canSend());
    late(stale?{...info(quick,'a'),status:'STARTED',terminal_at:null}:info(quick,'a'));
    await until('released turn without execution stream appears',()=>node('conversation').textContent.includes(answer));
    await settle();
    assert.equal(historyReads(),beforeReleaseReads+2,'each admission and release reads the timeline once');
    assert.equal(calls.filter(call=>call.key===`/api/executions/${quick}/events`).length,0);
    assert.equal(node('detail-turn').value,'a-run');assert.equal(node('prompt').value,'My private draft');
    assert.equal(node('planning').checked,true);assert.equal(node('thinking').value,'3');assert.equal(document.activeElement,node('prompt'));
  }

  const streamed='a-released-before-tail';
  executions.set(streamed,{...info(streamed,'a'),status:'STARTED',terminal_at:null});
  streamBlocks.set(streamed,{});sessions.get('a').active_execution_id=streamed;
  await until('remote execution stream starts',()=>Boolean(streamBlocks.get(streamed).controller));await settle();
  const beforeStreamReads=historyReads(),streamedTimeline=timeline('a');
  timelineOverrides.set('a',{...streamedTimeline,items:[...streamedTimeline.items,{...streamedTimeline.items[0],execution_id:streamed,user_input:'Committed with execution stream'}]});
  const beforeLostTail=calls.length;
  executions.set(streamed,info(streamed,'a'));
  sessions.get('a').active_execution_id=null;sessions.get('a').revision++;
  await until('release with no execution tail enables sending',()=>canSend());
  await until('release without snapshot loads committed turn',()=>node('conversation').textContent.includes('Committed with execution stream'));
  assert.equal(historyReads(),beforeStreamReads+1,'lost execution tail has one exact History read');
  const releaseReads=calls.slice(beforeLostTail);
  assert.equal(releaseReads.filter(call=>call.key===`/api/executions/${streamed}`).length,0,'exact terminal History already proves status');
  assert.equal(releaseReads.find(call=>call.key==='/api/sessions/a').query.execution_id,streamed);
  const remoteStream=streamBlocks.get(streamed).controller;
  remoteStream.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(info(streamed,'a'))+'\n\n'));remoteStream.close();
  await settle();
  assert.equal(historyReads(),beforeStreamReads+1,'a tardy optional tail does not read History a second time');

  for(const metadataOnly of [false,true]){
    const marker=`Retry committed history ${metadataOnly}`, prior=historyReads();
    const old=timeline('a');
    timelineOverrides.set('a',{...old,items:[...old.items,{...old.items[0],execution_id:`a-retry-${metadataOnly}`,user_input:marker}]});
    if(metadataOnly)unavailableTimelines.add('a');else networkFailures.add('GET /api/sessions/a');
    sessions.get('a').revision++;
    await until('failed history read attempted',()=>historyReads()>prior);await settle();
    assert.ok(!node('conversation').textContent.includes(marker));
    const failedReads=historyReads(),source=sessionSources.at(-1);
    source.snapshot();source.snapshot();await settle();
    assert.equal(historyReads(),failedReads,'duplicate frames do not retry failed reads');
    unavailableTimelines.delete('a');networkFailures.delete('GET /api/sessions/a');
    source.onerror();source.snapshot();
    await until('same revision reconnect retries history',()=>node('conversation').textContent.includes(marker));await settle();
    assert.equal(historyReads(),failedReads+1,'reconnect retries the missing history once');
    source.onerror();source.snapshot();await settle();
    assert.equal(historyReads(),failedReads+1,'successful history is not reread on reconnect');
    assert.equal(node('prompt').value,'My private draft');
  }

  for(const newerMetadata of [false,true]){
    const marker=`Reconnect while history pending ${newerMetadata}`,old=timeline('a');
    timelineOverrides.set('a',{...old,items:[...old.items,{...old.items[0],execution_id:`a-pending-${newerMetadata}`,user_input:marker}]});
    const delayed=deferred('GET /api/sessions/a'),source=sessionSources.at(-1);
    sessions.get('a').revision++;await delayed.requested;
    const pendingReads=historyReads();
    source.onerror();source.snapshot();source.snapshot();await settle();
    assert.equal(historyReads(),pendingReads,'in-flight history request remains deduplicated');
    if(newerMetadata){
      const record=sessions.get('a');
      // Advance the HTTP view without publishing that SSE revision yet.
      Object.defineProperty(record,'revision',{value:record.revision+1,writable:true,configurable:true,enumerable:true});
      delayed({session:{...record},timeline:null,timeline_error:'History temporarily unavailable'});
    }else delayed.reject(new Error('transient history failure'));
    await until('pending failure recovers after reconnect',()=>node('conversation').textContent.includes(marker));await settle();
    assert.equal(historyReads(),pendingReads+1,'one retry satisfies reconnect during pending request');
    assert.equal(node('prompt').value,'My private draft');
    if(newerMetadata){sessions.set('a',{...sessions.get('a')});await settle();}
  }

  // A local stream may not observe another process's writes. Explicit HTTP
  // refresh must take newer metadata without treating HTTP idle as a release.
  const staleSource=sessionSources.at(-1),httpRevision=sessions.get('a').revision+1;
  detailResponses.set('/api/sessions/a',{session:{...sessions.get('a'),revision:httpRevision,status:'CLOSING',active_execution_id:'a-live'},timeline:timeline('a')});
  await refresh();
  const refreshedSource=sessionSources.at(-1);
  assert.notEqual(refreshedSource,staleSource);assert.equal(staleSource.closed,true);
  assert.equal(canSend(),false);
  assert.match(node('session-details').textContent,/CLOSING/);
  assert.match(node('session-details').textContent,/a-live/);
  assert.equal(node('prompt').value,'My private draft');
  const staleCalls=calls.length;
  staleSource.onmessage({data:JSON.stringify({revision:httpRevision+1,status:'OPEN',active_execution_id:null})});
  refreshedSource.onmessage({data:JSON.stringify({revision:httpRevision-1,status:'OPEN',active_execution_id:null})});
  await settle();assert.equal(node('send').disabled,true);assert.equal(calls.length,staleCalls);
  detailResponses.set('/api/sessions/a',{session:{...sessions.get('a'),revision:httpRevision+1,status:'OPEN',active_execution_id:null},timeline:timeline('a')});
  await refresh();assert.equal(node('send').disabled,true,'newer HTTP idle alone cannot authorize sending');
  detailResponses.delete('/api/sessions/a');
  sessions.get('a').revision=httpRevision+1;
  await until('fresh SSE confirms HTTP idle',()=>canSend());

  const beforeExternal=sessionSources.at(-1),sameRevision=sessions.get('a').revision;
  const realSnapshot=EventSource.prototype.snapshot;
  EventSource.prototype.snapshot=function(){
    if(this.id==='a')this.onmessage?.({data:JSON.stringify({status:'OPEN',active_execution_id:'a-live',revision:sameRevision})});
    else realSnapshot.call(this);
  };
  detailResponses.set('/api/sessions/a',{session:{...sessions.get('a'),active_execution_id:'a-live'},timeline:timeline('a')});
  await refresh();
  assert.notEqual(sessionSources.at(-1),beforeExternal,'explicit Refresh resubscribes even at unchanged admission revision');
  assert.equal(beforeExternal.closed,true);assert.equal(canSend(),false);
  assert.equal(node('prompt').value,'My private draft');
  EventSource.prototype.snapshot=realSnapshot;detailResponses.delete('/api/sessions/a');
  sessionSources.at(-1).snapshot();await settle();assert.equal(node('send').disabled,false);

  const admissionSource=sessionSources.at(-1);
  const rejected=deferred('POST /api/sessions/a/messages');
  const sending=node('composer').requestSubmit();await rejected.requested;
  const attempts=calls.filter(call=>call.key==='/api/sessions/a/messages').length;
  await node('composer').requestSubmit();
  assert.equal(calls.filter(call=>call.key==='/api/sessions/a/messages').length,attempts,'in-flight send guard precedes network admission');
  node('prompt').value='Edited while another client won';
  sessions.get('a').active_execution_id='a-live';
  rejected({code:'SESSION_BUSY'},409);await sending;
  assert.equal(canSend(),false);assert.equal(node('prompt').value,'Edited while another client won');
  const replacement=sessionSources.at(-1);
  assert.equal(replacement,admissionSource,'observed busy owner avoids an unnecessary reconnect');
  await select('#session=b');
  assert.equal(replacement.closed,true);
  replacement.onmessage({data:JSON.stringify({status:'CLOSED',active_execution_id:'a-live'})});
  assert.equal(node('conversation-title').textContent,'Beta');assert.equal(node('send').disabled,false);
  node('prompt').value='Other tab/session draft';
  await select('#session=a');
  assert.equal(node('prompt').value,'Edited while another client won');assert.equal(canSend(),false);
  const current=sessionSources.at(-1);
  current.listeners.get('session_error')({data:'{"error_code":"AUTHORIZATION_DENIED"}'});
  assert.equal(current.closed,true);assert.equal(node('send').disabled,true);
  current.onmessage({data:JSON.stringify({status:'OPEN',active_execution_id:null})});
  assert.equal(node('send').disabled,true,'late frames after a terminal error cannot reopen sending');
  sessions.get('a').active_execution_id=null;
  await refresh();await until('explicit refresh resubscribes',()=>canSend());
  assert.equal(node('prompt').value,'Edited while another client won');
  const synchronized=sessionSources.at(-1);
  const accepted=deferred('POST /api/sessions/a/messages');
  const acceptedSend=node('composer').requestSubmit();await accepted.requested;
  executions.set('a-fast',info('a-fast','a'));
  sessions.get('a').active_execution_id='a-fast';await settle();
  sessions.get('a').active_execution_id=null;await settle();
  assert.equal(node('send').disabled,true,'an unfinished POST stays fenced even after observed release');
  accepted({execution_id:'a-fast'},202);await acceptedSend;
  assert.equal(sessionSources.at(-1),synchronized,'observed admission and release reuse the existing subscription');
  assert.equal(node('send').disabled,false);
  node('prompt').value='No observed owner transition';
  const fast=deferred('POST /api/sessions/a/messages');
  const fastSend=node('composer').requestSubmit();await fast.requested;
  executions.set('a-instant',info('a-instant','a'));
  fast({execution_id:'a-instant'},202);await fastSend;
  assert.notEqual(sessionSources.at(-1),synchronized,'idle without an observed admission needs one fresh authoritative snapshot');
  assert.equal(node('send').disabled,false);
  // Admission reuses only its current observation, whether SSE wins or loses
  // the POST race. Ordinary navigation must retain fresh execution reads.
  for(const order of ['observed','pending','post-first','terminal']) {
    await select('#session=b');await select('#session=a');await until('admission ready',()=>canSend());
    const id=`a-admission-${order}`,before=calls.length;
    executions.set(id,{...info(id,'a'),status:order==='terminal'?'SUCCEEDED':'STARTED',terminal_at:null});
    streamBlocks.set(id,{});
    const accepted=deferred('POST /api/sessions/a/messages');node('prompt').value=`Send ${order}`;
    const sending=node('composer').requestSubmit();await accepted.requested;
    if(order==='pending') {
      const pending=deferred(`GET /api/executions/${id}`);
      sessions.get('a').active_execution_id=id;await pending.requested;
      accepted({execution_id:id});await settle();pending(executions.get(id));await sending;
    } else if(order==='post-first') {
      const source=sessionSources.at(-1),snapshot=source.snapshot;
      source.snapshot=()=>{};sessions.get('a').active_execution_id=id;
      accepted({execution_id:id});await sending;source.snapshot=snapshot;source.snapshot();
    } else if(order==='terminal') {
      sessions.get('a').active_execution_id=id;sessions.get('a').active_execution_id=null;
      accepted({execution_id:id});await sending;
    } else {
      sessions.get('a').active_execution_id=id;
      await until('admission observer opens',()=>Boolean(streamBlocks.get(id).controller));
      accepted({execution_id:id});await sending;
    }
    if(order!=='terminal') {
      await until('admission live stream opens',()=>Boolean(streamBlocks.get(id).controller));
      const snapshot=info(id,'a');executions.set(id,snapshot);
      const controller=streamBlocks.get(id).controller;
      controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(snapshot)+'\n\n'));controller.close();
      sessions.get('a').active_execution_id=null;
    }
    await until('admission released',()=>!node('send').disabled);await settle();
    const reads=calls.slice(before);
    assert.equal(reads.filter(call=>call.method==='GET' && call.key===`/api/executions/${id}`).length,1,order);
    assert.equal(reads.filter(call=>call.method==='GET' && call.key==='/api/sessions').length,0,order);
    assert.ok(reads.some(call=>call.method==='GET' && call.key==='/api/sessions/a'),'admission still reads committed/pending timeline');
  }

  // A successful POST does not authorize a late read to select a different
  // history turn, navigate back to this session, or overwrite another draft.
  for(const destination of ['history','session','session-denied']) {
    await select('#session=b');await select('#session=a');await until('selection race ready',()=>!node('send').disabled);
    const accepted=deferred('POST /api/sessions/a/messages');node('prompt').value='Accepted message';
    const sending=node('composer').requestSubmit();await accepted.requested;
    const timelineRead=deferred('GET /api/sessions/a');accepted({execution_id:'a-instant'});await timelineRead.requested;
    if(destination==='history') {
      if(node('inspector').hidden)node('inspector-toggle').click();
      node('detail-turn').value='a-run';await node('detail-turn').onchange();
    } else {await select('#session=b');node('prompt').value='Private B draft';node('prompt').focus();}
    const before=calls.length;
    if(destination==='session-denied')timelineRead({code:'AUTHORIZATION_DENIED'},403);
    else timelineRead({session:sessions.get('a'),timeline:timeline('a')});
    await sending;
    assert.equal(calls.slice(before).filter(call=>call.key==='/api/executions/a-instant').length,0);
    if(destination==='history')assert.equal(node('detail-turn').value,'a-run');
    else {
      assert.equal(location.hash,'#session=b');assert.equal(node('conversation-title').textContent,'Beta');
      assert.equal(node('prompt').value,'Private B draft');assert.equal(document.activeElement,node('prompt'));
    }
  }
  const beforeNavigation=calls.length;await select('#session=a&execution=a-run');
  assert.ok(calls.slice(beforeNavigation).some(call=>call.key==='/api/executions/a-run'),'navigation retains authority read');

  // Losing session access after admission must erase stale content and keep
  // controls disabled, just as a normal selection read failure does.
  await until('denial case ready',()=>!node('send').disabled);
  const acceptedAfterRevocation=deferred('POST /api/sessions/a/messages');node('prompt').value='Accepted before revocation';
  const deniedSend=node('composer').requestSubmit();await acceptedAfterRevocation.requested;
  const deniedTimeline=deferred('GET /api/sessions/a');acceptedAfterRevocation({execution_id:'a-instant'});await deniedTimeline.requested;
  deniedTimeline({code:'AUTHORIZATION_DENIED'},403);await deniedSend;
  assert.equal(node('send').disabled,true);assert.equal(node('conversation-title').textContent,'Conversation unavailable');
  assert.doesNotMatch(node('conversation').textContent,/a answer/);
  console.log('Session synchronization preserves drafts, focus and selected history; admission, reconnect, stale frames and typed errors remain fenced');
  process.exit(0);
}
if(process.argv[3]==='unavailable') {
  const denied=()=>response({error_code:'AUTHORIZATION_DENIED'},404);
  await until('restored unavailable session',()=>node('conversation-title').textContent==='Conversation unavailable');
  assert.equal(node('send').disabled,true);assert.equal(node('prompt').disabled,true);
  assert.equal(node('current-status').textContent,'Conversation unavailable');
  assert.match(node('conversation').textContent,/current Runtime/);
  assert.ok(!calls.some(call=>call.method==='POST' || call.key.includes('old-run')),'restoring an unavailable session never creates it or loads its execution');
  node('prompt').value='Keep this draft';await node('composer').requestSubmit();
  assert.ok(!calls.some(call=>call.method==='POST'),'programmatic send also requires loaded session metadata');
  await select('#session=a');
  assert.equal(node('send').disabled,false);assert.match(node('conversation').textContent,/a answer/);
  node('prompt').value='Retained draft';
  sessions.get('a').active_execution_id='live-run';executions.set('live-run',{...info('live-run','a'),status:'STARTED'});streamBlocks.set('live-run',{});
  await select('#session=a');await until('live observation opened',()=>Boolean(streamBlocks.get('live-run').controller));
  const stream=sessionSources.at(-1);
  detailResponses.set('/api/sessions/a',denied);
  await select('#session=a');
  assert.equal(stream.closed,true,'same-session reopen denial stops its existing observation');
  assert.equal(node('current-status').textContent,'Conversation unavailable');
  assert.equal(node('send').disabled,true);assert.equal(node('send').type,'submit');
  assert.doesNotMatch(node('conversation').textContent,/a answer/);assert.equal(node('session-details').textContent,'');
  assert.equal(node('prompt').value,'Retained draft');
  const readCount=calls.length;await settle();assert.equal(calls.length,readCount,'unavailable resources do not restart observation');
  detailResponses.delete('/api/sessions/a');sessions.get('a').active_execution_id=null;
  await refresh();assert.equal(node('conversation-title').textContent,'Alpha');assert.equal(node('send').disabled,false);
  assert.equal(node('prompt').value,'Retained draft');assert.match(node('conversation').textContent,/a answer/);
  detailResponses.set('/api/sessions/a',denied);node('refresh').click();
  await until('refresh denial clears metadata',()=>node('conversation-title').textContent==='Conversation unavailable');
  assert.equal(node('send').disabled,true);assert.doesNotMatch(node('conversation').textContent,/a answer/);
  // A late failure cannot clear a newer navigation or a newer successful read.
  detailResponses.delete('/api/sessions/a');
  const late=deferred('GET /api/sessions/a');const oldSelection=select('#session=a');await late.requested;
  await select('#session=b');late({error_code:'AUTHORIZATION_DENIED'},404);await oldSelection;
  assert.equal(node('conversation-title').textContent,'Beta');assert.equal(node('send').disabled,false);
  const oldRead=deferred('GET /api/sessions/a');const pending=select('#session=a');await oldRead.requested;
  delays.delete('GET /api/sessions/a');await refresh();oldRead({error_code:'AUTHORIZATION_DENIED'},404);await pending;
  assert.doesNotMatch(node('notice').textContent,/AUTHORIZATION_DENIED/);
  assert.equal(node('conversation-title').textContent,'Alpha');assert.equal(node('send').disabled,false);
  const sdk={execution_id:'a-run',agent_run_seq:1,model_request_seq:1,purpose:'agent',status:'SUCCEEDED',model:{},content_included:true,request:{messages:[{kind:'request',parts:[{part_kind:'user-prompt',content:'Retained model input'}]}]},response:{kind:'response',parts:[{part_kind:'text',content:'Retained model output'}]}};
  detailResponses.set('/api/executions/a-run/models',{items:[sdk],next_cursor:null});
  await select('#session=a');await node('native-mode').click();assert.match(node('conversation').textContent,/Retained model input/);
  detailResponses.set('/api/executions/a-run',denied);node('refresh').click();
  await until('original record unavailable',()=>node('execution-meta').textContent.includes('Execution unavailable'));
  assert.doesNotMatch(node('conversation').textContent,/Retained model (input|output)/);
  assert.match(node('conversation').textContent,/Execution unavailable/);
  detailResponses.delete('/api/executions/a-run');await refresh();assert.match(node('conversation').textContent,/Retained model input/);
  for(const mode of ['native-mode','activity-mode']) {
    await select('#session=a');await node(mode).click();
    assert.equal(node('composer').hidden,true);assert.equal(node('inspector').hidden,mode!=='activity-mode');
    if(mode==='activity-mode')assert.equal(node('conversation-column').hidden,true);
    detailResponses.set('/api/sessions/a',denied);node('refresh').click();
    await until('reading mode session unavailable',()=>node('conversation-title').textContent==='Conversation unavailable');
    assert.equal(node('composer').hidden,false);assert.equal(node('send').disabled,true);assert.equal(node('inspector').hidden,true);
    detailResponses.delete('/api/sessions/a');await refresh();
    assert.equal(node('conversation-title').textContent,'Alpha');assert.equal(node('send').disabled,false);
    assert.match(node('conversation').textContent,/a answer/);assert.doesNotMatch(node('conversation').textContent,/Loading model records/);
  }
  // Metadata reads use the newest request for each execution, in either outcome order.
  for(const newestFails of [false,true]) {
    const id=newestFails?'new-denial':'new-success',old=deferred(`GET /api/executions/${id}`);
    const pending=select(`#view=executions&execution=${id}`);await old.requested;delays.delete(`GET /api/executions/${id}`);
    if(newestFails)detailResponses.set(`/api/executions/${id}`,denied);
    const list=newestFails?null:deferred('GET /api/executions');node('refresh').click();
    if(list)await list.requested;else await until('newest denial',()=>node('execution-meta').textContent.includes('Execution unavailable'));
    old(newestFails?info(id,null):{error_code:'AUTHORIZATION_DENIED'},newestFails?200:404);await pending;
    assert.equal(node('export').disabled,newestFails);
    assert.match(node('execution-meta').textContent,newestFails?/Execution unavailable/:/SUCCEEDED/);
    if(!newestFails)assert.doesNotMatch(node('notice').textContent,/AUTHORIZATION_DENIED/);
    if(list){list({items:[...executions.values()],next_cursor:null});await settle();}
  }
  networkFailures.add('GET /api/executions/offline');await select('#view=executions&execution=offline');
  assert.match(node('execution-meta').textContent,/Execution unavailable/);assert.equal(node('export').disabled,true);
  networkFailures.delete('GET /api/executions/offline');
  detailResponses.set('/api/executions/gone',denied);await select('#view=executions&execution=gone');
  assert.match(node('execution-meta').textContent,/Execution unavailable/);assert.equal(node('export').disabled,true);
  assert.equal(node('current-status').textContent,'Execution unavailable');assert.equal(node('inspector-content').textContent,'');
  detailResponses.delete('/api/executions/gone');await refresh();assert.match(node('execution-meta').textContent,/SUCCEEDED/);
  detailResponses.set('/api/executions/gone',denied);node('refresh').click();
  await until('execution refresh unavailable',()=>node('execution-meta').textContent.includes('Execution unavailable'));
  assert.equal(node('export').disabled,true);assert.equal(node('inspector-content').textContent,'');
  // Watch denial is terminal for that observer, including with a loaded metadata record.
  executions.set('watch-denied',{...info('watch-denied',null),status:'STARTED'});
  detailResponses.set('/api/executions/watch-denied/events',denied);
  await select('#view=executions&execution=watch-denied');
  await until('watch paused',()=>node('connection').textContent.includes('Paused'));
  assert.match(node('execution-meta').textContent,/Execution unavailable/);
  const count=calls.filter(call=>call.key.includes('watch-denied')).length;await settle();
  assert.equal(calls.filter(call=>call.key.includes('watch-denied')).length,count);
  // Observer readback can update metadata without cancelling the selected turn's detail load.
  sessions.get('a').active_execution_id='observer-run';executions.set('observer-run',{...info('observer-run','a'),status:'STARTED'});streamBlocks.set('observer-run',{});
  await select('#session=a&execution=a-run');await node('chat-mode').click();await tab('history').click();
  await until('observer opened',()=>Boolean(streamBlocks.get('observer-run').controller));
  const selectionRead=deferred('GET /api/executions/observer-run');node('detail-turn').value='observer-run';const selectionPending=node('detail-turn').onchange();await selectionRead.requested;delays.delete('GET /api/executions/observer-run');
  executions.set('observer-run',{...info('observer-run','a'),status:'SUCCEEDED'});sessions.get('a').active_execution_id=null;
  streamBlocks.get('observer-run').controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('observer-run'))+'\n\n'));streamBlocks.get('observer-run').controller.close();
  await until('observer completed',()=>node('connection').textContent.includes('Complete'));
  selectionRead(executions.get('observer-run'));await selectionPending;
  assert.match(node('inspector-content').textContent,/History marker/);
  assert.ok(calls.some(call=>call.key==='/api/executions/observer-run/history'));
  // A newer SSE snapshot also outranks an older failed metadata refresh.
  sessions.get('a').active_execution_id='snapshot-run';executions.set('snapshot-run',{...info('snapshot-run','a'),status:'STARTED'});streamBlocks.set('snapshot-run',{});
  await select('#session=a&execution=snapshot-run');await until('snapshot observer opened',()=>Boolean(streamBlocks.get('snapshot-run').controller));
  const staleRefresh=deferred('GET /api/executions/snapshot-run');node('refresh').click();await staleRefresh.requested;delays.delete('GET /api/executions/snapshot-run');
  streamBlocks.get('snapshot-run').controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(info('snapshot-run','a'))+'\n\n'));
  await until('new snapshot applied',()=>node('execution-meta').textContent.includes('SUCCEEDED'));
  staleRefresh({error_code:'AUTHORIZATION_DENIED'},404);await settle();
  assert.match(node('execution-meta').textContent,/SUCCEEDED/);assert.equal(node('export').disabled,false);
  assert.doesNotMatch(node('notice').textContent,/AUTHORIZATION_DENIED/);
  assert.ok(!sessionSources.at(-1).closed);
  assert.ok(!calls.some(call=>call.method==='POST'),'all recovery remains read-only');
  await select('#');assert.equal(node('new-session').disabled,false);await node('new-session').click();
  assert.equal(node('new-dialog').open,true,'explicit new conversation remains available');
  console.log('Unavailable selection contracts passed');process.exit(0);
}
await select('#session=a');
assert.equal(node('conversation-title').textContent,'Alpha');
assert.match(node('conversation').textContent,/a answer/);
assert.doesNotMatch(node('conversation').textContent,/Original request timeline/);
assert.equal(node('request-context')?.hidden ?? true,true);
assert.equal(node('native-mode').className.includes('active'),false);
if(process.argv[3]==='attempts') {
  const id='retry-root';
  executions.set(id,{...info(id,null),status:'STARTED'});streamBlocks.set(id,{});
  await select('#execution='+id);await until('attempt stream opened',()=>Boolean(streamBlocks.get(id).controller));
  let cursor=0;
  const emit=(event_type,stream_attempt_seq=1,extra={},depth=0)=>streamBlocks.get(id).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',cursor:'cursor-'+(++cursor),item:{execution_id:depth?'child':id,depth,event:{event_type,payload:{agent_run_seq:1,model_request_seq:1,stream_attempt_seq,...extra}}}})+'\n\n'));
  const committed=new Map(),modelPath=`/api/executions/${id}/models`;
  detailResponses.set(modelPath,url=>({items:[committed.get(Number(url.searchParams.get('model_request_seq')))].filter(Boolean),next_cursor:null}));
  const commit=(request,text)=>{
    const item={execution_id:id,agent_run_seq:1,model_request_seq:request,status:'SUCCEEDED',content_included:true,response:{parts:[{part_kind:'text',content:text}]}};
    committed.set(request,item);
    streamBlocks.get(id).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'model',item:{item:{...item,content_included:false,response:null},visibility:'durable_history'}})+'\n\n'));
  };
  const active=()=>node('execution-live').children.filter(item=>item.className==='stream-attempt');
  const failed=()=>node('execution-live').children.filter(item=>item.className==='tool-message failed-attempt');
  emit('MODEL_ATTEMPT_STARTED');emit('ASSISTANT_TEXT_DELTA',1,{text:'abandoned answer',part_index:0,part_start:true});emit('ASSISTANT_THINKING_DELTA',1,{text:'abandoned thought'});
  await until('first attempt displayed before completion',()=>active().some(item=>item.textContent.includes('abandoned answer')));
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:2,text:'separate request'});
  emit('MODEL_REQUEST_FINISHED',1,{model_request_seq:2,status:'SUCCEEDED'});
  commit(2,'separate request');await until('separate request canonical response',()=>active().some(item=>item.textContent.includes('separate request')));
  emit('MODEL_ATTEMPT_FINISHED',1,{status:'FAILED',retry_scheduled:true});emit('MODEL_ATTEMPT_STARTED',2,{replaces_stream_attempt_seq:1});emit('ASSISTANT_TEXT_DELTA',2,{text:'**winning answer',part_index:0,part_start:true});
  await until('replacement displayed',()=>active().some(item=>item.textContent.includes('winning answer')));
  assert.equal(failed().length,1);assert.equal(failed()[0].open,false);assert.match(failed()[0].textContent,/partial content is not an answer/);
  assert.match(failed()[0].textContent,/abandoned answer/);assert.match(failed()[0].textContent,/abandoned thought/);
  assert.ok(active().every(item=>!item.textContent.includes('abandoned')));assert.ok(active().some(item=>item.textContent.includes('separate request')));
  failed()[0].open=true;failed()[0].ontoggle();
  emit('MODEL_ATTEMPT_STARTED',1);emit('MODEL_ATTEMPT_FINISHED',1,{status:'FAILED'});emit('ASSISTANT_TEXT_DELTA',1,{text:'late old delta'});emit('ASSISTANT_TEXT_DELTA',2,{text:' + more',part_index:0,part_start:false});
  emit('MODEL_ATTEMPT_FINISHED',1,{status:'FAILED'},1);
  await until('current attempt continued',()=>active().some(item=>item.textContent.includes('winning answer + more')));
  assert.equal(failed()[0].open,true);assert.doesNotMatch(node('execution-live').textContent,/late old delta/);
  const old=streamBlocks.get(id).controller;old.close();await until('retry stream reconnected',()=>streamBlocks.get(id).controller!==old);
  emit('MODEL_ATTEMPT_STARTED',2);emit('ASSISTANT_TEXT_DELTA',2,{text:' + resumed',part_index:0,part_start:false});
  await until('resumed current attempt',()=>active().some(item=>item.textContent.includes('winning answer + more + resumed')));
  assert.equal(failed()[0].open,true);assert.match(failed()[0].textContent,/abandoned answer/);
  emit('MODEL_ATTEMPT_FINISHED',2,{status:'SUCCEEDED'});emit('MODEL_ATTEMPT_STARTED',3,{replaces_stream_attempt_seq:null});emit('ASSISTANT_TEXT_DELTA',3,{text:' + continued**',part_index:1,part_start:true});
  await until('successful continuation appended',()=>active().some(item=>item.textContent.includes('winning answer + more + resumed + continued')));
  assert.equal(failed().length,1,'normal continuation must not fail a successful transport');
  assert.ok(active().some(item=>descendants(item).some(part=>part.innerHTML.includes('<strong>winning answer + more + resumed + continued</strong>'))));
  emit('MODEL_ATTEMPT_FINISHED',3,{status:'SUCCEEDED'});
  await settle();assert.ok(active().some(item=>item.textContent.includes('LIVE RESPONSE') && item.textContent.includes('winning answer')),'transport completion is not logical request completion');
  emit('MODEL_REQUEST_FINISHED',3,{status:'SUCCEEDED',message_seq:7});
  await until('completed preview hidden while waiting for canonical',()=>active().some(item=>item.textContent.includes('awaiting committed response')));
  assert.ok(active().every(item=>!item.textContent.includes('winning answer')));
  commit(1,'winning answer + more + resumed + continued');
  await until('winner confirmed',()=>active().some(item=>item.textContent.includes('COMPLETED MODEL RESPONSE') && item.textContent.includes('winning answer')));
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:5,text:'old A ',part_index:0,part_start:true});
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:5,text:'keep B',part_index:1,part_start:true});
  emit('MODEL_ATTEMPT_FINISHED',1,{model_request_seq:5,status:'SUCCEEDED'});
  emit('MODEL_ATTEMPT_STARTED',2,{model_request_seq:5,replaces_stream_attempt_seq:null});
  emit('ASSISTANT_TEXT_DELTA',2,{model_request_seq:5,text:'new A ',part_index:0,part_start:true});
  await until('part update keeps other parts',()=>active().some(item=>item.textContent.includes('new A keep B')));
  assert.ok(active().every(item=>!item.textContent.includes('old A')));
  emit('ASSISTANT_TEXT_DELTA',2,{model_request_seq:5,text:'',part_index:0,part_start:true});
  await until('empty part clears only its previous content',()=>active().some(item=>item.textContent.includes('keep B')) && active().every(item=>!item.textContent.includes('new A')));
  emit('MODEL_ATTEMPT_FINISHED',2,{model_request_seq:5,status:'SUCCEEDED'});emit('MODEL_REQUEST_FINISHED',2,{model_request_seq:5,status:'SUCCEEDED'});
  commit(5,'keep B');
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:6,text:'stale snapshot',part_index:0,part_start:true});
  emit('MODEL_ATTEMPT_FINISHED',1,{model_request_seq:6,status:'SUCCEEDED'});emit('MODEL_ATTEMPT_STARTED',2,{model_request_seq:6,replaces_stream_attempt_seq:null});
  await until('successful prefix before cursor gap',()=>active().some(item=>item.textContent.includes('stale snapshot')));
  emit('STREAM_RESET');emit('ASSISTANT_TEXT_DELTA',2,{model_request_seq:6,text:'disconnected tail',part_index:0,part_start:false});
  await until('gap tail displayed separately',()=>active().some(item=>item.textContent.includes('disconnected tail') && item.textContent.includes('noncontiguous fragment')));
  assert.ok(active().every(item=>!item.textContent.includes('stale snapshot')));
  assert.ok(active().some(item=>item.textContent.includes('winning answer')),'completed logical responses survive another request gap');
  assert.ok(failed().some(item=>item.textContent.includes('abandoned answer')),'gaps preserve failed attempt diagnostics');
  emit('MODEL_ATTEMPT_FINISHED',2,{model_request_seq:6,status:'SUCCEEDED'});emit('MODEL_REQUEST_FINISHED',2,{model_request_seq:6,status:'SUCCEEDED'});
  commit(6,'verified gap response');
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:7,text:'old-head ',part_index:0,part_start:true});
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:7,text:'old-tail',part_index:1,part_start:true});
  emit('MODEL_ATTEMPT_FINISHED',1,{model_request_seq:7,status:'SUCCEEDED'});emit('MODEL_ATTEMPT_STARTED',2,{model_request_seq:7,replaces_stream_attempt_seq:null});
  emit('ASSISTANT_TEXT_DELTA',2,{model_request_seq:7,text:'new-only',part_index:0,part_start:true});
  await until('partial overlap remains explicitly live',()=>active().some(item=>item.textContent.includes('new-onlyold-tail') && item.textContent.includes('LIVE RESPONSE')));
  emit('MODEL_ATTEMPT_FINISHED',2,{model_request_seq:7,status:'SUCCEEDED'});emit('MODEL_REQUEST_FINISHED',2,{model_request_seq:7,status:'SUCCEEDED'});
  await until('logical finish hides unverified old tail',()=>active().every(item=>!item.textContent.includes('old-tail')));
  const delayedCanonical=deferred(`GET ${modelPath}`);commit(7,'new-only');await delayedCanonical.requested;
  assert.ok(active().every(item=>!item.textContent.includes('new-only')),'metadata-only completion cannot validate preview text');
  assert.ok(active().some(item=>item.textContent.includes('winning answer')),'another logical request keeps its canonical response');
  delayedCanonical.reject(new Error('Synthetic unavailable read'));
  await until('canonical read failure stays non-answer',()=>active().some(item=>item.textContent.includes('Committed response read unavailable')));
  assert.ok(active().every(item=>!item.textContent.includes('old-tail') && !item.textContent.includes('new-only')));
  const pending=active().find(item=>item.textContent.includes('request 7'));
  await descendants(pending).find(item=>item.tagName==='BUTTON' && item.textContent==='Load committed response').click();
  await until('canonical final replaces partial-overlap preview',()=>active().some(item=>item.textContent.includes('COMPLETED MODEL RESPONSE') && item.textContent.includes('new-only')));
  assert.ok(active().every(item=>!item.textContent.includes('old-tail') && !item.textContent.includes('old-head')));
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:8,text:'unverified hidden response',part_index:0,part_start:true});
  emit('MODEL_REQUEST_FINISHED',1,{model_request_seq:8,status:'SUCCEEDED'});commit(8,'unavailable body');
  committed.set(8,{...committed.get(8),content_included:false,response:null});
  await until('metadata without retained content is not a final answer',()=>active().some(item=>item.textContent.includes('request 8') && item.textContent.includes('Committed response content unavailable')));
  assert.ok(active().every(item=>!item.textContent.includes('unverified hidden response') && !item.textContent.includes('unavailable body')));
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:3,text:'cancelled partial'});emit('MODEL_ATTEMPT_FINISHED',1,{model_request_seq:3,status:'CANCELLED',retry_scheduled:false});
  await until('cancelled partial hidden from answer',()=>failed().some(item=>item.textContent.includes('CANCELLED') && item.textContent.includes('cancelled partial')));
  assert.ok(active().every(item=>!item.textContent.includes('cancelled partial')));
  emit('ASSISTANT_TEXT_DELTA',1,{model_request_seq:4,text:'terminal partial'});
  await until('last partial displayed',()=>active().some(item=>item.textContent.includes('terminal partial')));
  executions.set(id,{...info(id,null),status:'FAILED'});streamBlocks.get(id).controller.close();
  await until('failure learned by readback',()=>node('connection').textContent==='Observation: FAILED');
  assert.ok(failed().some(item=>item.textContent.includes('terminal partial')));assert.ok(active().every(item=>!item.textContent.includes('terminal partial')));
  detailResponses.set('/api/executions/a-run/models',{items:[{execution_id:'a-run',agent_run_seq:1,model_request_seq:1,status:'SUCCEEDED',model:{},request:{messages:[]},response:{parts:[{part_kind:'text',content:'stored winner'}]},stream_attempts:[{stream_attempt_seq:1,status:'FAILED',response:{parts:[{part_kind:'text',content:'stored failed partial'}]},retry_scheduled:true},{stream_attempt_seq:2,status:'SUCCEEDED',response:null,retry_scheduled:false},{stream_attempt_seq:3,status:'SUCCEEDED',response:null,retry_scheduled:false}]}],next_cursor:null});
  await select('#session=a');
  await node('native-mode').click();
  await until('historical failed attempt retained',()=>node('conversation').textContent.includes('stored failed partial'));
  const history=descendants(node('conversation')).filter(item=>item.className==='stream-attempt-history');
  assert.equal(history.length,3);assert.equal(history[0].open,false);assert.match(history[0].textContent,/partial content is not an answer/);
  assert.match(history[0].textContent,/stored failed partial/);assert.doesNotMatch(history[1].textContent,/stored failed partial/);
  assert.match(node('conversation').textContent,/stored winner/);
  for(const status of ['FAILED','CANCELLED']) {
    detailResponses.set('/api/executions/a-run/models',{items:[{execution_id:'a-run',agent_run_seq:1,model_request_seq:1,status,model:{},content_included:true,request:{messages:[]},response:{parts:[{part_kind:'text',content:'completed prefix interrupted tail'}]},stream_attempts:[{stream_attempt_seq:1,status:'SUCCEEDED',response:null},{stream_attempt_seq:2,status,response:{parts:[{part_kind:'text',content:'interrupted tail'}]},retry_scheduled:false}]}],next_cursor:null});
    await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Refresh requests').click();
    const aggregate=descendants(node('conversation')).find(item=>item.tagName==='DETAILS' && item.children[0]?.textContent.startsWith('Incomplete SDK response'));
    assert.ok(aggregate);assert.match(aggregate.children[0].textContent,new RegExp(status+'.*diagnostic aggregate, not a completed answer'));
    assert.match(aggregate.textContent,/completed prefix interrupted tail/);
    assert.ok(descendants(node('conversation')).some(item=>item.className==='native-status' && item.textContent===status));
    const segments=descendants(node('conversation')).filter(item=>item.className==='stream-attempt-history');
    assert.match(segments[0].textContent,/attempt 1 · SUCCEEDED/);assert.doesNotMatch(segments[0].textContent,/completed prefix|interrupted tail/);
    assert.match(segments[1].textContent,new RegExp(status+'.*partial content is not an answer'));assert.match(segments[1].textContent,/interrupted tail/);
    assert.ok(!descendants(node('conversation')).some(item=>item.tagName==='SUMMARY' && item.textContent==='SDK response'),'failed logical aggregates are never labeled as ordinary successful responses');
  }
  await select('#session=b');assert.doesNotMatch(node('conversation').textContent,/winning answer|abandoned answer|stored failed partial/);
  console.log('Attempt UI isolates active answers, retains failed trace, reconnects and keeps historical selection separate');process.exit(0);
}
if(process.argv[3]==='tools') {
  const id='a-tools', turn={execution_id:id,status:'STARTED',user_input:'Use tools',conversation_committed:false,items:[],process:[]};
  sessions.get('a').active_execution_id=id;executions.set(id,{...info(id,'a'),status:'STARTED'});
  const older={...timeline('a').items[0],items:[{item_kind:'thinking',content:'Earlier reasoning'}]};
  timelineOverrides.set('a',{items:[older,turn],next_cursor:null});streamBlocks.set(id,{});
  await select('#session=a');await until('tool stream opened',()=>streamBlocks.get(id).controller);
  const emit=(type,item,cursor=null,order)=>streamBlocks.get(id).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type,item,cursor,order})+'\n\n'));
  const event=(event_type,payload)=>emit('event',{execution_id:id,depth:0,event:{event_type,payload}});
  const delta=(name,part,fields,cursor)=>streamBlocks.get(id).controller.enqueue(new TextEncoder().encode(
    'id: '+JSON.stringify([id,cursor])+'\nevent: '+name+'\ndata: '+JSON.stringify({execution_id:id,part,...fields})+'\n\n'));
  const article=()=>descendants(node('conversation')).find(item=>item.dataset.execution===id);
  const olderArticle=()=>descendants(node('conversation')).find(item=>item.dataset.execution===older.execution_id);
  const processArea=()=>article()?.children.find(item=>item.className==='turn-process');
  const tool={kind:'tool',key:'tool:call',tool_name:'lookup',argument_preview:'README.md',status:'RUNNING',position:[2,0]};
  const laterTool={kind:'tool',key:'tool:later',tool_name:'secondary',status:'RUNNING',position:[2,1]};
  const initialThinking='  SDK thinking\n<literal>  ',sdkThinking=initialThinking+'complete phase';
  assert.equal(processArea().hidden,true,'no process is inferred before observable data arrives');
  assert.ok(!descendants(article()).some(item=>item.className==='badge' && item.textContent==='STARTED'),
    'Chat omits the turn STARTED footer badge');
  assert.doesNotMatch(article().textContent,/Incomplete turn; history is not yet committed/);
  assert.equal(sessionSources.at(-1).url.searchParams.get('view'),'chat');
  assert.equal(calls.filter(call=>call.key==='/api/executions/'+id+'/events').length,0,'Chat uses its session EventSource only');
  delta('text','1.1.1.0',{start:true,text:'Superseded preview'},'old-text');
  delta('text','1.1.1.0',{start:true},'empty-start');
  delta('text','1.1.1.0',{text:'First answer'},'answer');
  const spinningThoughts=()=>descendants(node('live')).filter(item=>item.className==='tool-message process-running' && item.body);
  delta('thinking','1.2.1.0',{start:true,text:'Superseded hidden thought'},'old-attempt-thinking');
  await until('active thinking spins',()=>spinningThoughts().some(item=>item.body.textContent==='Superseded hidden thought'));
  event('MODEL_ATTEMPT_FINISHED',{agent_run_seq:1,model_request_seq:2,stream_attempt_seq:1,status:'FAILED'});
  await until('failed attempt removes its thinking spinner',()=>!spinningThoughts().length);
  delta('thinking','1.2.2.0',{start:true,text:initialThinking},'thinking-start');
  await until('retry current thinking spins',()=>spinningThoughts().some(item=>item.body.textContent===initialThinking));
  delta('thinking','1.2.2.0',{text:'complete phase'},'thinking-more');
  delta('thinking','1.2.1.0',{text:'Late stale thought'},'discarded-attempt');
  event('ASSISTANT_PART_COMPLETED',{agent_run_seq:1,model_request_seq:2,stream_attempt_seq:1,part_index:0,duration_ms:999});
  delta('text','1.2.2.1',{start:true,text:'Intermediate'},'intermediate');
  delta('text','1.4.1.0',{start:true,text:'Final reply'},'final');
  emit('process',laterTool,'later-tool-cursor',[1,3,0]);emit('process',tool,'tool-cursor',[1,1,1]);
  const liveParts=()=>({children:node('live').children.filter(item=>item.className==='stream-attempt')
    .flatMap(item=>item.parts.children),textContent:node('live').textContent});
  await until('live process and answer share the turn',()=>liveParts()?.textContent.includes('lookup · README.mdIn progress') && article().textContent.includes('First answer') && article().textContent.includes(sdkThinking));
  assert.ok(article().contains(node('live')));
  assert.doesNotMatch(article().textContent,/Superseded preview|Superseded hidden thought|Late stale thought/);
  const liveThought=liveParts().children[2];
  assert.equal(Boolean(liveThought.open),false,'live positioned thinking starts collapsed');
  assert.equal(spinningThoughts().length,0,'following answer and newer request stop older thinking');
  assert.equal(liveThought.children[0].textContent,'Thinking','text transitions and stale attempt events cannot invent timings');
  liveThought.open=true;
  const first=liveParts().children[1];
  assert.equal(first.tagName,'DETAILS');
  assert.equal(first.name,'','tool cards do not write the native disclosure group name');
  assert.ok(first.className.split(' ').includes(liveThought.className));
  assert.equal(first.children[0].tagName,'SUMMARY');
  assert.equal(first.children[0].textContent,'lookup · README.md');
  assert.equal(Boolean(first.open),false);
  assert.ok(first.className.split(' ').includes('process-running'));
  assert.equal(first.children[0].getAttribute('aria-label'),'lookup · README.md · In progress');
  assert.ok(!descendants(article()).some(item=>item.tagName==='BUTTON' && item.textContent==='Copy'));
  first.open=true;
  const mixedOrder=parent=>parent.children.map(row=>row.className.split(' ').includes('tool-message') && row.children[0]?.className==='tool-name' && row.children[0].textContent.replace(/(?:\d+)(?:\.\d+)? [ms]+$/, '') || row.body?.textContent || row.markdownBody?.textContent.trim() || row.textContent.trim());
  assert.deepEqual(mixedOrder(liveParts()),['First answer','lookup · README.md',sdkThinking,'Intermediate','secondary','Final reply']);
  assert.equal(processArea().hidden,true,'positioned tools are not repeated in Process');
  assert.equal(first.children[1].getAttribute('aria-live'),'polite');
  const unranked={...tool,position:null};
  emit('process',{...unranked,status:'SUCCEEDED',elapsed_ms:125,argument_preview:undefined});emit('process',unranked);
  const modelError='Correct the <workspace> path.\nThen retry.';
  emit('process',{...laterTool,status:'FAILED',error_code:'AUTHORIZATION_DENIED',error_message:modelError,exception:'internal stack trace'});
  await until('safe failure reason is displayed on its tool',()=>liveParts().children[4]?.textContent.includes(modelError));
  assert.equal(liveParts().children[4].children[0].textContent,'secondary','absent safe preview is not synthesized');
  assert.equal(liveParts().children[4].children[1].textContent,'Failed\n'+modelError);
  assert.doesNotMatch(liveParts().children[4].textContent,/internal stack trace|Permission denied/);
  await until('completed tool cannot be reopened by replay',()=>first.children[1].textContent==='Completed');
  assert.equal(liveParts().children[1],first);
  assert.equal(first.open,true,'tool completion preserves disclosure state');
  assert.ok(!first.className.split(' ').includes('process-running'));
  assert.equal(first.children[0].textContent,'lookup · README.md125 ms');
  assert.equal(first.children[0].getAttribute('aria-label'),'lookup · README.md · Completed · 125 ms');

  const old=streamBlocks.get(id).controller;old.close();
  await until('process stream reconnected',()=>streamBlocks.get(id).controller!==old);
  assert.equal(streamBlocks.get(id).resumeCursor,'tool-cursor');
  const completedThinking=sdkThinking+' + continuation';
  delta('thinking','1.2.2.0',{text:' + continuation'},'resume-thinking');
  await until('stable native part continues after reconnect',()=>liveThought.body.textContent===completedThinking);
  event('ASSISTANT_PART_COMPLETED',{agent_run_seq:1,model_request_seq:2,stream_attempt_seq:2,part_index:0,duration_ms:375});
  await until('server timing populates exact observed segment',()=>liveThought.children[0].textContent==='Thinking375 ms');
  emit('process',unranked);await settle();
  assert.deepEqual(mixedOrder(liveParts()),['First answer','lookup · README.md',completedThinking,'Intermediate','secondary','Final reply']);
  assert.equal(liveThought.open,true,'new thinking deltas preserve the user-opened disclosure');

  const saved={...turn,status:'SUCCEEDED',conversation_committed:true,items:[
    {item_kind:'assistant',content:'First answer'},
    {item_kind:'tool_call',tool_call_id:'call',content:null},
    {item_kind:'thinking',content:completedThinking,duration_ms:375},
    {item_kind:'assistant',content:'Intermediate'},
    {item_kind:'tool_call',tool_call_id:'later',content:null},
    {item_kind:'tool_result',content:'Private saved result'},
    {item_kind:'assistant',content:'Final reply'},
  ],process:[{...tool,status:'SUCCEEDED',duration_ms:140},{...laterTool,status:'FAILED',error_code:'AUTHORIZATION_DENIED',error_message:modelError}]};
  const modelReads=()=>calls.filter(call=>call.key==='/api/executions/'+id+'/models').length;
  const readsBeforeCommit=modelReads();
  event('MODEL_REQUEST_FINISHED',{agent_run_seq:1,model_request_seq:1,stream_attempt_seq:1,status:'SUCCEEDED'});
  await settle();
  assert.equal(node('live-activity'),undefined,'ordinary model lifecycle is not disclosed in Chat');
  const modelPreview=node('live').children.find(item=>item.className==='stream-attempt');
  assert.equal(modelPreview.label.hidden,true,'normal model status belongs to the Activity disclosure, not Chat');
  assert.equal(modelPreview.label.textContent,'');
  const expectedOrder=['First answer','lookup · README.md',completedThinking,'Intermediate','secondary','Final reply'];
  assert.deepEqual(mixedOrder(liveParts()),expectedOrder,'completed model preview retains its inline order until History');
  assert.equal(liveParts().children[1],first);
  const previousArticle=olderArticle(),previousThinking=descendants(previousArticle).find(item=>item.tagName==='DETAILS');
  previousThinking.open=true;previousThinking.children[0].focus();
  const previousLive=node('live'),finalThought='Final thinking span';
  delta('thinking','1.4.1.1',{start:true,text:'Final thinking'},'final-thinking-start');
  await until('last thinking span starts',()=>spinningThoughts().some(item=>item.body.textContent==='Final thinking'));
  // Hold the scheduled paint: canonical History is allowed to arrive before it.
  const schedule=requestAnimationFrame,cancel=cancelAnimationFrame;
  let paintQueued=false;globalThis.requestAnimationFrame=()=>{paintQueued=true;return -1;};
  globalThis.cancelAnimationFrame=id=>{if(id!==-1)cancel(id);};
  delta('thinking','1.4.1.1',{text:' span'},'final-thinking-tail');
  event('ASSISTANT_PART_COMPLETED',{agent_run_seq:1,model_request_seq:4,stream_attempt_seq:1,part_index:1,duration_ms:0});
  event('MODEL_ATTEMPT_FINISHED',{agent_run_seq:1,model_request_seq:4,stream_attempt_seq:1,status:'SUCCEEDED'});
  await until('last thinking timing is queued',()=>paintQueued);
  assert.doesNotMatch(previousLive.textContent,/Final thinking span/);
  saved.items.push({item_kind:'thinking',content:finalThought,duration_ms:0});
  expectedOrder.push(finalThought);
  timelineOverrides.set('a',{items:[older,saved],next_cursor:null});
  executions.set(id,info(id,'a'));sessions.get('a').active_execution_id=null;
  const savedParts=()=>article()?.children.find(item=>item.className==='turn-saved-answers');
  await until('committed process replaces the preview',()=>!article()?.contains(node('live')) && savedParts()?.textContent.includes('lookup · README.md140 ms'));
  globalThis.requestAnimationFrame=schedule;globalThis.cancelAnimationFrame=cancel;
  assert.equal(savedParts().children.at(-1).children[0].textContent,'Thinking0 ms',
    'canonical hydration preserves a completed duration even before the queued paint');
  assert.equal(olderArticle(),previousArticle,'terminal History leaves older article nodes untouched');
  assert.equal(previousThinking.open,true);
  assert.equal(document.activeElement,previousThinking.children[0]);
  assert.equal(node('live'),previousLive);
  assert.deepEqual(mixedOrder(savedParts()),expectedOrder);
  assert.equal(savedParts().children[4].children[1].textContent,'Failed\n'+modelError);
  assert.equal(savedParts().children[1].tagName,'DETAILS');
  assert.equal(savedParts().children[1].children[0].textContent,'lookup · README.md140 ms','durable server time replaces the live tool preview');
  assert.equal(savedParts().children[1].open,true,'the same committed tool retains its open disclosure');
  assert.ok(!descendants(savedParts()).some(item=>item.tagName==='BUTTON' && item.textContent==='Copy'));
  const savedThought=descendants(article()).filter(item=>item.tagName==='DETAILS' && item.body?.textContent===completedThinking);
  assert.equal(savedThought.length,1);
  assert.equal(savedThought[0].open,true,'exact committed thinking keeps its existing disclosure state');
  assert.ok(!savedThought[0].className.includes('process-running'),'committed thinking is not running');
  assert.equal(savedThought[0].children[0].textContent,'Thinking375 ms','canonical History uses its exact recorded duration');
  assert.equal(article().textContent.match(/First answer/g).length,1);
  assert.equal(modelReads(),readsBeforeCommit,'Chat terminal readback never loads retained model contents');
  assert.doesNotMatch(article().textContent,/Private saved result/);
  await select('#session=b');assert.doesNotMatch(node('conversation').textContent,/SDK thinking|lookupCompleted/);
  await select('#session=a');
  assert.deepEqual(mixedOrder(savedParts()),expectedOrder);
  assert.ok(descendants(article()).some(item=>item.tagName==='PRE' && item.textContent===completedThinking));
  assert.match(savedParts().textContent,/Thinking375 ms/,'cold-reopened History retains thinking time without prior browser observations');
  assert.match(savedParts().textContent,/Thinking0 ms/,'a real zero duration also survives reopen');
  assert.doesNotMatch(olderArticle().textContent,/ ms/,'older archived thoughts without a duration remain untimed');
  assert.match(savedParts().textContent,/lookup · README\.md140 ms/,'cold-reopened History retains the saved tool elapsed time');
  assert.equal(savedParts().children[4].children[0].textContent,'secondary','missing preview and elapsed remain blank');
  assert.equal(savedParts().children[4].children[1].textContent,'Failed\n'+modelError,'cold History preserves exactly what the model received');

  const session=sessions.get('a'),remote='remote-process',replacement='next-remote-process';
  const remoteTurn={...turn,execution_id:remote,user_input:'External question'};
  const replacementTurn={...remoteTurn,execution_id:replacement,user_input:'Replacement question'};
  const executionRequests=()=>calls.filter(call=>[remote,replacement].some(id=>call.key==='/api/executions/'+id+'/events'));
  const readCount=()=>calls.filter(call=>call.key==='/api/sessions/a' && call.method==='GET').length;
  const remoteArticle=id=>descendants(node('conversation')).find(item=>item.dataset.execution===id);
  const remoteTool={...tool,key:'tool:remote',tool_name:'External lookup',argument_preview:null};
  const remoteResult={...remoteTool,status:'SUCCEEDED',duration_ms:240};
  const historyRelease=deferred('GET /api/sessions/a'),source=sessionSources.at(-1);
  source.process(remote,{...remoteTool,key:'tool:too-early',tool_name:'Before occupancy'});
  session.local_execution=false;executions.set(remote,{...info(remote,'a'),status:'STARTED'});
  session.active_execution_id=remote;
  await historyRelease.requested;
  const initialReadCount=readCount();
  source.process('older-execution',{...remoteTool,tool_name:'Must not render'});
  source.process(remote,remoteTool);source.process(remote,remoteResult);
  await until('remote process renders without execution SSE',()=>node('conversation').textContent.includes('External lookup240 msCompleted'));
  assert.equal(readCount(),initialReadCount,'tool notices cannot trigger history reads');
  assert.equal(executionRequests().length,0,'external owner never opens the polling execution event endpoint');
  assert.equal(calls.filter(call=>call.key==='/api/executions/'+remote).length,1,'external owner metadata is read once');
  const activeTimeline={items:[saved,remoteTurn],next_cursor:null};
  timelineOverrides.set('a',activeTimeline);
  historyRelease({session:{...session},timeline:activeTimeline});
  await until('remote committed input uses the same external process preview',()=>remoteArticle(remote)?.textContent.includes('External lookup240 msCompleted'));

  const replacementRead=deferred('GET /api/sessions/a');
  executions.set(replacement,{...info(replacement,'a'),status:'STARTED'});
  session.active_execution_id=replacement; // Deliberately same revision.
  await replacementRead.requested;
  source.process(remote,{...remoteTool,tool_name:'Stale terminal frame'});
  source.process(replacement,{...remoteTool,tool_name:'New lookup'});
  await until('replacement process isolated',()=>node('conversation').textContent.includes('New lookupIn progress'));
  assert.match(remoteArticle(remote).textContent,/External lookup240 msCompleted/,'keep known old tool state until canonical readback');
  assert.doesNotMatch(node('conversation').textContent,/Before occupancy|Must not render|Stale terminal frame/);
  assert.equal(canSend(),false);
  const finishedRemote={...remoteTurn,status:'SUCCEEDED',conversation_committed:true,process:[remoteResult],items:[{item_kind:'assistant',content:'External answer'}]};
  const replacementTimeline={items:[saved,finishedRemote,replacementTurn],next_cursor:null};
  timelineOverrides.set('a',replacementTimeline);
  replacementRead({session:{...session},timeline:replacementTimeline});
  await until('same-revision replacement reads the previous committed turn',()=>remoteArticle(remote)?.textContent.includes('External answer'));
  assert.match(remoteArticle(remote).textContent,/External lookup240 msCompleted/,'remote notice and committed history share the elapsed field');
  assert.equal(canSend(),false,'older completion must not unlock a replacement owner');
  assert.match(remoteArticle(replacement).textContent,/New lookupIn progress/);
  source.process(replacement,{...remoteTool,tool_name:'New lookup',status:'FAILED'});
  await until('failure without a code is explicit',()=>remoteArticle(replacement).textContent.includes('No reason provided.'));

  const terminalRead=deferred('GET /api/sessions/a');
  session.active_execution_id=null; // Another same-revision authoritative release.
  await terminalRead.requested;
  source.process(replacement,{...remoteTool,tool_name:'Stale after release'});
  const pendingReads=readCount();
  source.snapshot(); // A duplicate idle snapshot can arrive before terminal History returns.
  node('chat-mode').click();
  assert.match(remoteArticle(replacement).textContent,/New lookupFailed/,'duplicate idle keeps observed tool rows until canonical readback');
  assert.equal(readCount(),pendingReads,'duplicate idle must not repeat the terminal read');
  const finishedReplacement={...replacementTurn,status:'SUCCEEDED',conversation_committed:true,process:[],items:[{item_kind:'assistant',content:'Replacement answer'}]};
  const terminalTimeline={items:[saved,finishedRemote,finishedReplacement],next_cursor:null};
  terminalRead({code:'SESSION_TURN_PENDING'},409);
  await settle();
  source.snapshot();
  await settle();
  assert.equal(readCount(),pendingReads,'pending does not poll or reread on a duplicate snapshot');
  assert.match(remoteArticle(replacement).textContent,/New lookupFailed/);
  assert.doesNotMatch(node('notice').textContent,/SESSION_TURN_PENDING|Runtime read unavailable/);
  timelineOverrides.set('a',terminalTimeline);
  source.disconnect();
  await until('reconnect reads the now-committed turn',()=>remoteArticle(replacement)?.textContent.includes('Replacement answer'));
  assert.equal(readCount(),pendingReads+1,'reconnect makes one exact read');
  assert.doesNotMatch(node('conversation').textContent,/Stale after release|New lookup/);
  assert.equal(executionRequests().length,0);
  assert.equal(node('send').disabled,false);
  // A replacement owner supersedes a pending exact read, even if that response arrives last.
  const superseded='superseded-terminal',successor='successor-after-pending';
  const successorTurn={...remoteTurn,execution_id:successor,user_input:'New owner input'};
  executions.set(superseded,{...info(superseded,'a'),status:'STARTED'});
  executions.set(successor,{...info(successor,'a'),status:'STARTED'});
  timelineOverrides.set('a',{items:[...terminalTimeline.items,{...remoteTurn,execution_id:superseded}],next_cursor:null});
  session.active_execution_id=superseded;
  await until('superseded turn active input',()=>remoteArticle(superseded)?.textContent.includes('External question'));
  const stalePending=deferred('GET /api/sessions/a');
  session.active_execution_id=null;
  await stalePending.requested;
  delays.delete('GET /api/sessions/a');
  session.revision++;
  const successorRead=deferred('GET /api/sessions/a');
  session.active_execution_id=successor;
  await successorRead.requested;
  delays.delete('GET /api/sessions/a');
  const beforeStale=readCount();
  stalePending({code:'SESSION_TURN_PENDING'},409);
  await settle();
  assert.equal(readCount(),beforeStale,'a superseded pending turn cannot start another exact read');
  assert.doesNotMatch(node('notice').textContent,/SESSION_TURN_PENDING|Runtime read unavailable/);
  successorRead({session:{...session},timeline:{items:[successorTurn],next_cursor:null}});
  await until('new owner readback remains active',()=>remoteArticle(successor)?.textContent.includes('New owner input'));
  assert.equal(canSend(),false);
  console.log('Public process survives reconnect, commit and external-owner transitions without polling the execution');process.exit(0);
}
if(process.argv[3]==='thinking') {
  assert.equal(node('thinking').value,'0','the first visible effort is Low');
  assert.match(html, /id="thinking" type="range" min="0" max="4" step="1"/);
  const efforts=['low','medium','high','xhigh','max'],labels=['Low','Medium','High','Extra high','Maximum'];
  for(const [index,effort] of efforts.entries()) {
    node('thinking').value=String(index);node('thinking').oninput();
    assert.equal(node('thinking-value').textContent,labels[index]);
    assert.equal(node('thinking').getAttribute('aria-valuetext'),labels[index]);
    await refresh();assert.equal(node('thinking').value,String(index));
    node('prompt').value='Effort '+effort;node('planning').checked=true;await node('composer').requestSubmit();
    const request=calls.findLast(call=>call.method==='POST' && call.key==='/api/sessions/a/messages');
    assert.equal(request.body.thinking,effort);assert.equal(request.body.planning,true);
    assert.equal(Object.hasOwn(request.body,'memory_scope'),false);assert.equal(Object.hasOwn(request.body,'files'),false);
  }
  sessions.get('a').status='CLOSED';await refresh();assert.equal(node('thinking').disabled,true);
  sessions.get('a').status='OPEN';await refresh();assert.equal(node('thinking').disabled,false);
  const submitted=calls.findLast(call=>call.method==='POST' && call.key==='/api/sessions/a/messages');
  console.log('THINKING_REQUEST='+JSON.stringify(submitted.body));
  console.log('Thinking keeps the request selection without hiding returned content');process.exit(0);
}
if(process.argv[3]==='protocols') {
  const path='/api/executions/a-run/models';
  const bodies=[
    ['openai-responses',{model:'sample',instructions:'response instructions',previous_response_id:'resp-previous',input:[{role:'user',content:[{type:'input_text',text:'native input'}]},{type:'function_call',call_id:'call-r',name:'lookup',arguments:'{"key":1}'},{type:'function_call_output',call_id:'call-r',output:'tool output'},{type:'reasoning',summary:[{type:'summary_text',text:'brief summary'}],encrypted_content:'opaque-reasoning'},{type:'unknown_input',custom:{keep:true}}]}],
    ['anthropic',{model:'sample',system:[{type:'text',text:'anthropic system'}],messages:[{role:'assistant',content:[{type:'thinking',thinking:'public thought',signature:'signature-1'},{type:'redacted_thinking',data:'opaque-block'},{type:'tool_use',id:'call-a',name:'lookup',input:{key:2}}]},{role:'user',content:[{type:'tool_result',tool_use_id:'call-a',content:'tool answer'}]}]}],
  ];
  const item={execution_id:'a-run',agent_run_seq:1,model_request_seq:1,purpose:'agent',status:'SUCCEEDED',model:{},client_requests_included:true,client_requests:bodies.map(([api,body])=>({api,body:Buffer.from(JSON.stringify(body)).toString('base64'),body_encoding:'base64',response:null}))};
  detailResponses.set(path,{items:[item],next_cursor:null});
  await node('native-mode').click();
  await descendants(node('conversation')).find(value=>value.tagName==='BUTTON' && value.textContent==='Original HTTP diagnostics').click();
  let content=node('conversation').textContent;
  for(const value of ['response instructions','native input','call-r','tool output','brief summary','opaque-reasoning','unknown_input','resp-previous'])assert.ok(content.includes(value),value);
  assert.match(content,/top-level instructions and input are separate fields/);assert.match(content,/Display order does not imply provider processing order/);
  assert.match(content,/Provider-returned reasoning summary/);assert.match(content,/not readable reasoning/);assert.doesNotMatch(content,/no messages field/);
  const picker=descendants(node('conversation')).find(value=>value.tagName==='SELECT' && value.className==='native-request');picker.value='a-run:1:1:1';picker.onchange();
  content=node('conversation').textContent;
  for(const value of ['anthropic system','public thought','signature-1','opaque-block','call-a','tool answer'])assert.ok(content.includes(value),value);
  assert.match(content,/Top-level system/);assert.match(content,/Separate from messages/);
  assert.match(content,/Opaque provider thinking data/);
  console.log('Native Responses and Anthropic content preserve protocol blocks, references and opaque reasoning fields');process.exit(0);
}
if(process.argv[3]==='diagnostics') {
  const diagnostics={started_at:'2026-01-01T00:00:00Z',headers_received_ns:10,first_chunk_ns:20,last_chunk_ns:30,received_chunks:2,received_bytes:84,read_outcome:'error',read_error_type:'httpx2.RemoteProtocolError',read_finished_ns:40,close_started_ns:50,close_finished_ns:60,sdk_entered_ns:15,sdk_iteration_error_ns:45,sdk_iteration_error_type:'openai.APIConnectionError',request_id:'req-safe',http_version:'HTTP/2'};
  const attempt={api:'openai-chat-completions',body:null,record_http_bodies:false,diagnostics,response:{body:null,status_code:200,format:'sse',complete:false}};
  const attempts=[attempt,{...attempt,diagnostics:null},{...attempt,record_http_bodies:true,diagnostics:{protocol_terminal:'[DONE]',sdk_entered_ns:0,sdk_close_finished_ns:20},response:{...attempt.response,complete:true}}, {...attempt,diagnostics:{protocol_terminal:null}}, {...attempt,diagnostics:{protocol_terminal:'response.failed'},response:{...attempt.response,complete:true}}, {...attempt,response:null,diagnostics:{sdk_entry_error_ns:7,sdk_entry_error_type:'asyncio.exceptions.CancelledError'}}, {...attempt,response:{...attempt.response,format:'json'},diagnostics:{read_outcome:'eof',read_finished_ns:10}}];
  detailResponses.set('/api/executions/a-run/models',{items:[{execution_id:'a-run',agent_run_seq:1,model_request_seq:1,purpose:'agent',status:'FAILED',model:{},client_requests_included:true,client_requests:attempts}],next_cursor:null});
  await openOriginal();
  const pick=index=>{const picker=descendants(node('conversation')).find(value=>value.dataset.requestFocus==='reader:selection');picker.value='a-run:1:1:'+index;picker.onchange();};
  const panel=()=>descendants(node('conversation')).find(value=>value.className==='native-response');
  const notes=()=>descendants(node('conversation')).filter(value=>value.className==='source-note').map(value=>value.textContent).join('\n');
  assert.match(panel().textContent,/HTTP 200 · SSE terminal unknown/);assert.doesNotMatch(panel().textContent,/incomplete/);
  assert.match(node('conversation').textContent,/HTTP body recording is disabled/);assert.doesNotMatch(node('conversation').textContent,/Readable view unavailable/);
  assert.match(notes(),/HTTP read: error \(httpx2.RemoteProtocolError\)/);assert.match(notes(),/HTTP close: finished/);
  assert.match(notes(),/SDK stream observations: entered · iteration error \(openai.APIConnectionError\)/);
  await descendants(node('conversation')).find(value=>value.tagName==='BUTTON' && value.textContent==='Inspect request').click();
  const metadata=descendants(node('conversation')).find(value=>value.className==='native-envelope native-info');
  assert.equal(metadata.hidden,false);const value=JSON.parse(metadata.children.find(child=>child.tagName==='PRE').textContent);
  assert.deepEqual(value.diagnostics,diagnostics);assert.equal(value.record_http_bodies,false);
  pick(1);assert.match(panel().textContent,/SSE terminal unknown/);assert.doesNotMatch(notes(),/HTTP read:|HTTP close:|SDK stream observations:/);
  pick(2);assert.match(panel().textContent,/SSE terminal: \[DONE\]/);assert.match(notes(),/SDK stream observations: entered · close finished/);assert.doesNotMatch(notes(),/HTTP read:|exhausted/,'A protocol terminal does not invent EOF or SDK exhaustion');
  pick(3);assert.match(panel().textContent,/SSE terminal not seen/);assert.doesNotMatch(notes(),/HTTP read:|SDK stream observations:/);
  pick(4);assert.match(panel().textContent,/SSE terminal: response.failed/);assert.doesNotMatch(panel().textContent,/complete|success/);
  pick(5);assert.match(panel().textContent,/No response observed/);assert.match(notes(),/SDK stream observations: entry error \(asyncio.exceptions.CancelledError\)/);assert.doesNotMatch(notes(),/HTTP read:|HTTP close:/);
  pick(6);assert.match(panel().textContent,/body EOF observed/);assert.match(notes(),/HTTP read: eof/);assert.match(node('conversation').textContent,/HTTP body recording is disabled/);
  console.log('Attempt diagnostics preserve full metadata and keep HTTP, protocol terminal and SDK observations distinct');process.exit(0);
}
if(process.argv[3]==='sdk') {
  const path='/api/executions/a-run/models';
  const sdk={execution_id:'a-run',agent_run_seq:1,model_request_seq:1,purpose:'agent',status:'SUCCEEDED',model:{},content_included:true,request:{messages:[
    {kind:'request',instructions:'dynamic instruction',parts:[{part_kind:'system-prompt',content:'system first'},{part_kind:'user-prompt',content:'<script>user second</script>'}]},
    {kind:'response',parts:[{part_kind:'tool-call',tool_name:'lookup',tool_call_id:'call-1',args:{id:1}}]},
    {kind:'request',parts:[{part_kind:'tool-return',tool_name:'lookup',tool_call_id:'call-1',content:'result third'},{part_kind:'user-prompt',content:[{kind:'binary',media_type:'image/png',size:24,digest:'metadata-only'}]}]},
  ],parameters:{instruction_parts:[{content:'effective instruction'}],function_tools:[{name:'lookup',parameters_json_schema:{type:'object'}}]}},response:{kind:'response',parts:[{part_kind:'text',content:'answer'}]},client_requests_included:false};
  detailResponses.set(path,url=>{assert.equal(url.searchParams.get('include_content'),'true');assert.equal(url.searchParams.has('include_client_requests'),false);return {items:[sdk],next_cursor:null};});
  await node('native-mode').click();
  const content=node('conversation').textContent;
  assert.match(content,/reconstructed from retained context/);assert.doesNotMatch(content,/Readable view unavailable/);
  const parts=descendants(node('conversation')).filter(item=>item.className==='sdk-part');
  assert.deepEqual(parts.map(item=>item.children[0].textContent),['system-prompt','user-prompt','tool-call','tool-return','user-prompt']);
  for(const value of ['dynamic instruction','effective instruction','call-1','metadata-only','function_tools'])assert.ok(content.includes(value));
  assert.ok(parts[1].textContent.includes('<script>user second</script>'));assert.equal(parts[1].children[1].tagName,'PRE');
  assert.equal(descendants(node('conversation')).some(item=>item.tagName==='IMG'),false);
  // Switching sources starts a separate paged read, without passing the SDK cursor.
  detailResponses.set(path,url=>{assert.equal(url.searchParams.get('include_client_requests'),'true');assert.equal(url.searchParams.has('include_content'),false);assert.equal(url.searchParams.has('cursor'),false);return {items:[{...sdk,request:{},content_included:false,client_requests_included:true,client_requests:null}],next_cursor:null};});
  await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Original HTTP diagnostics').click();
  assert.match(node('conversation').textContent,/Original client messages were not recorded/);assert.doesNotMatch(node('conversation').textContent,/dynamic instruction/);
  detailResponses.set(path,{items:[sdk],next_cursor:null});
  await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Read model input').click();
  assert.match(node('conversation').textContent,/dynamic instruction/);
  const direct={...sdk,request:{},response:{kind:'response',parts:[{part_kind:'text',content:'direct result body'}]}};
  detailResponses.set(path,{items:[direct],next_cursor:null});
  await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Refresh requests').click();
  assert.match(node('conversation').textContent,/direct result body/);
  assert.match(node('conversation').textContent,/No retained SDK model input is available/);
  assert.match(node('conversation').textContent,/Missing model input does not identify the response source or establish whether external network calls occurred/);
  assert.doesNotMatch(node('conversation').textContent,/is_direct_result/);
  assert.doesNotMatch(node('conversation').textContent,/SDK preparation evidence|Model input captured at SDK preparation|dynamic instruction/);
  assert.ok(descendants(node('conversation')).some(item=>item.tagName==='SUMMARY' && item.textContent==='SDK response'));
  await tab('sdkmodels').click();
  assert.match(node('inspector-content').textContent,/SDK interaction 1/);
  assert.match(node('inspector-content').textContent,/direct result body/);
  assert.doesNotMatch(node('inspector-content').textContent,/SDK prompt architecture/);
  detailResponses.set(path,{items:[{...direct,content_included:false,response:null,stream_attempts:[{stream_attempt_seq:1,status:'FAILED',response:{parts:[{part_kind:'text',content:'not included partial'}]}}]}],next_cursor:null});
  await node('native-mode').click();
  await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Refresh requests').click();
  assert.match(node('conversation').textContent,/SDK content was not included/);
  assert.doesNotMatch(node('conversation').textContent,/direct result body|not included partial/);
  detailResponses.set(path,{items:[sdk],next_cursor:null});
  await tab('sdkmodels').click();assert.match(node('inspector-content').textContent,/effective instruction/);
  // A terminal metadata event must fetch SDK content even without client captures.
  await select('#session=b');
  executions.set('a-run',{...info('a-run'),status:'RUNNING'});streamBlocks.set('a-run',{});
  sessions.get('a').active_execution_id='a-run';
  detailResponses.set(path,url=>({items:[url.searchParams.has('model_request_seq')?{...sdk,model_request_seq:2,purpose:'compaction'}:{...sdk,status:'RUNNING',content_included:false,request:{}}],next_cursor:null}));
  const exactPath='/api/executions/a-run/models-exact';
  detailResponses.set(exactPath,url=>({items:url.searchParams.getAll('identity').map(value=>({...sdk,model_request_seq:Number(value.split(':')[1]),purpose:'compaction'}))}));
  await select('#session=a');await node('native-mode').click();
  assert.match(node('conversation').textContent,/not committed yet/);
  streamBlocks.get('a-run').controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'model',item:{item:{...sdk,model_request_seq:2,purpose:'compaction',request:{},content_included:false},visibility:'durable_history'}})+'\n\n'));
  await until('SDK terminal exact refresh',()=>descendants(node('conversation')).some(item=>item.tagName==='OPTION' && item.value==='a-run:1:2'));
  const picker=descendants(node('conversation')).find(item=>item.tagName==='SELECT' && item.className==='native-request');picker.value='a-run:1:2';picker.onchange();
  assert.match(node('conversation').textContent,/dynamic instruction/);assert.ok(calls.some(call=>call.key===exactPath && call.query.identities.includes('1:2') && call.query.include_content==='true' && !call.query.include_client_requests));
  console.log('SDK messages stay readable without HTTP capture, preserving ordered parts and separate instruction/tool metadata');process.exit(0);
}
if(process.argv[3]==='streaming') {
  const frames=new Map();let frameId=0;
  globalThis.requestAnimationFrame=callback=>{const id=++frameId;frames.set(id,callback);return id;};
  globalThis.cancelAnimationFrame=id=>frames.delete(id);
  const flushFrame=()=>{const pending=[...frames.values()];frames.clear();pending.forEach(callback=>callback(performance.now()));};
  const id='smooth-preview';sessions.get('a').active_execution_id=id;executions.set(id,{...info(id,'a'),status:'STARTED'});streamBlocks.set(id,{});
  await select('#session=a');const stream=streamBlocks.get(id);await until('streaming preview opened',()=>Boolean(stream.controller));
  const emit=(event_type,text,fragmented=false)=>{
    const bytes=new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:id,depth:0,event:{event_type,payload:{text}}}})+'\n\n');
    if(fragmented)for(const byte of bytes)stream.controller.enqueue(new Uint8Array([byte]));else stream.controller.enqueue(bytes);
  };
  emit('ASSISTANT_TEXT_DELTA','**Hello ');emit('ASSISTANT_TEXT_DELTA','你好🌱**',true);
  await until('queued live update',()=>frames.size>0);await new Promise(resolve=>setImmediate(resolve));
  assert.equal(frames.size,1,'Incoming deltas share a pending frame');assert.doesNotMatch(node('live').textContent,/Hello/);
  flushFrame();let expected='**Hello 你好🌱**';
  const message=node('live').children.find(item=>item.className.split(' ').includes('message')),body=message.children[0];
  const emitThinking=text=>stream.controller.enqueue(new TextEncoder().encode(
    'event: thinking\ndata: '+JSON.stringify({execution_id:id,text})+'\n\n'));
  node('prompt').focus();emit('ASSISTANT_TEXT_DELTA','\n\n- one');emitThinking('thinking');
  await until('next live frame',()=>frames.size>0);await new Promise(resolve=>setImmediate(resolve));flushFrame();expected+='\n\n- one';
  assert.equal(message.parentElement,node('live'));assert.equal(message.children.length,1);assert.equal(document.activeElement,node('prompt'));
  const thinking=descendants(node('live')).find(item=>item.className.split(' ').includes('tool-message') && item.textContent.startsWith('Thinking'));
  assert.equal(Boolean(thinking.open),false,'live fallback thinking starts collapsed');
  assert.ok(thinking.className.includes('process-running'));
  thinking.open=false;
  emitThinking(' continued');emit('ASSISTANT_TEXT_DELTA','\n- two');
  await until('thinking and Markdown frame',()=>frames.size>0);await new Promise(resolve=>setImmediate(resolve));flushFrame();expected+='\n- two';
  assert.ok(!thinking.className.includes('process-running'),'following fallback text stops thinking');
  assert.equal(thinking.open,false,'additional deltas must not reopen thinking the user collapsed');assert.match(thinking.textContent,/thinking continued/);
  const {renderMarkdown}=await import(messageURL);assert.equal(body.innerHTML,renderMarkdown(expected));
  // A paused/background animation frame keeps only current accumulated text.
  for(const part of ['\n\n[ref]', '[ref]: https://example.test\n', '\nfinal'])emit('ASSISTANT_TEXT_DELTA',part);
  await until('paused live frame',()=>frames.size>0);await new Promise(resolve=>setImmediate(resolve));assert.equal(frames.size,1);
  expected+='\n\n[ref][ref]: https://example.test\n\nfinal';flushFrame();assert.equal(body.innerHTML,renderMarkdown(expected));
  // Exercise the measured-cost fallback without depending on host parsing speed.
  const descriptor=Object.getOwnPropertyDescriptor(Element.prototype,'innerHTML');
  Object.defineProperty(body,'innerHTML',{get(){return descriptor.get.call(this);},set(value){const end=performance.now()+20;while(performance.now()<end){}descriptor.set.call(this,value);},configurable:true});
  for(let i=0;i<2;i++){emit('ASSISTANT_TEXT_DELTA',' costly');await until('costly frame',()=>frames.size>0);flushFrame();expected+=' costly';}delete body.innerHTML;
  emit('ASSISTANT_TEXT_DELTA',' bounded');await new Promise(resolve=>setImmediate(resolve));assert.equal(frames.size,0,'Expensive parsing is not rescheduled immediately on every frame');
  await until('bounded expensive render',()=>frames.size>0);flushFrame();expected+=' bounded';
  node('conversation').clientHeight=1;node('conversation').scrollTop=0;node('prompt').focus();
  emit('ASSISTANT_TEXT_DELTA',' discarded');emit('STREAM_RESET','');emit('ASSISTANT_TEXT_DELTA','**Restart 你好🌱**',true);
  await until('reset coalesced with latest text',()=>frames.size>0);await new Promise(resolve=>setImmediate(resolve));flushFrame();expected='**Restart 你好🌱**';
  assert.equal(body.innerHTML,renderMarkdown(expected));assert.equal(message.children.length,1);assert.equal(document.activeElement,node('prompt'));assert.equal(thinking.isConnected,false);
  assert.equal(node('conversation').scrollTop,0,'Streaming respects a reader away from the bottom');node('conversation').clientHeight=300;
  // A final snapshot flushes pending text even while animation frames are paused.
  const release=deferred('GET /api/sessions/a');emit('ASSISTANT_TEXT_DELTA',' terminal');expected+=' terminal';
  executions.set(id,info(id,'a'));sessions.get('a').active_execution_id=null;
  timelineOverrides.set('a',{items:[{...timeline('a').items[0],execution_id:id,items:[{item_kind:'assistant',content:expected}]}],next_cursor:null});
  stream.controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(info(id,'a'))+'\n\n'));stream.controller.close();
  await release.requested;assert.equal(body.innerHTML,renderMarkdown(expected));assert.equal(frames.size,0);release({session:sessions.get('a'),timeline:timeline('a')});
  await until('canonical final Markdown',()=>node('connection').textContent==='Observation: Complete');assert.equal(node('live').textContent,'');assert.match(node('conversation').textContent,/terminal/);
  // Navigation cancels an old pending preview instead of repainting it elsewhere.
  const next='smooth-next';sessions.get('a').active_execution_id=next;executions.set(next,{...info(next,'a'),status:'STARTED'});streamBlocks.set(next,{});
  await select('#session=a');await until('next stream opened',()=>Boolean(streamBlocks.get(next).controller));
  streamBlocks.get(next).controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:next,depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:'stale navigation text'}}}})+'\n\n'));
  await until('old selection frame',()=>frames.size>0);await select('#session=b');assert.equal(frames.size,0);flushFrame();assert.doesNotMatch(node('conversation').textContent,/stale navigation text/);
  const standalone='smooth-standalone';executions.set(standalone,{...info(standalone,null),status:'STARTED'});streamBlocks.set(standalone,{});
  await select('#execution='+standalone);await until('standalone stream opened',()=>Boolean(streamBlocks.get(standalone).controller));
  const standaloneStream=streamBlocks.get(standalone).controller;
  standaloneStream.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:standalone,depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:'standalone final text'}}}})+'\n\n'));
  await until('standalone final frame pending',()=>frames.size>0);executions.set(standalone,info(standalone,null));standaloneStream.close();
  await until('terminal readback after missing snapshot',()=>node('connection').textContent==='Observation: SUCCEEDED');
  assert.match(node('execution-live').textContent,/standalone final text/);assert.equal(frames.size,0,'Terminal readback flushes a paused frame without a snapshot');
  console.log('Live rendering contracts passed: coalescing, Unicode, stable controls, full Markdown, background resume, cost budget, final flush and navigation');process.exit(0);
}
if(process.argv[3]==='resume') {
  for(const transport of ['local','shared']) {
    const id=`${transport}-preview`;
    sessions.get('a').active_execution_id=id;
    executions.set(id,{...info(id,'a'),status:'STARTED'});
    streamBlocks.set(id,{});
    await select('#session=a');
    const stream=streamBlocks.get(id);
    await until(`${transport} stream opened`,()=>Boolean(stream.controller));
    const emit=(event_type,text,cursor,depth=0)=>stream.controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:depth?'child':id,depth,event:{event_type,payload:{text}}},cursor})+'\n\n'));
    emit('ASSISTANT_TEXT_DELTA','prefix ','checkpoint');
    emit('ASSISTANT_TEXT_DELTA','kept','checkpoint');
    emit('ASSISTANT_THINKING_DELTA','thought prefix','checkpoint');
    await until(`${transport} initial preview`,()=>node('live').textContent.includes('prefix kept') && node('live').textContent.includes('thought prefix'));
    const disconnected=stream.controller;
    disconnected.close();
    await until(`${transport} reconnect`,()=>stream.controller!==disconnected);
    assert.equal(stream.resumeCursor,'checkpoint','native EventSource resumes from that execution cursor');
    assert.equal(calls.filter(call=>call.key===`/api/executions/${id}/events`).length,0);
    assert.match(node('live').textContent,/prefix kept/,'Disconnect cannot discard the prefix acknowledged by the resumed cursor');
    assert.match(node('live').textContent,/thought prefix/);
    emit('ASSISTANT_TEXT_DELTA',' + suffix','next');
    emit('ASSISTANT_THINKING_DELTA',' + thought suffix','next');
    await until(`${transport} exact resume`,()=>node('live').textContent.includes('prefix kept + suffix') && node('live').textContent.includes('thought prefix + thought suffix'));
    emit('STREAM_RESET','', 'child-reset',1);
    emit('ASSISTANT_TEXT_DELTA',' + after child','after-child');
    await until(`${transport} child reset isolation`,()=>node('live').textContent.includes('prefix kept + suffix + after child'));
    assert.match(node('live').textContent,/thought prefix \+ thought suffix/);
    emit('STREAM_RESET','', 'root-reset');
    emit('ASSISTANT_TEXT_DELTA','rebuilt answer','rebuilt');
    emit('ASSISTANT_THINKING_DELTA','rebuilt thought','rebuilt');
    await until(`${transport} reset preview rebuilt`,()=>node('live').textContent.includes('rebuilt answer') && node('live').textContent.includes('rebuilt thought'));
    assert.doesNotMatch(node('live').textContent,/prefix kept|thought prefix|after child/);
    await select('#session=b');
  }
  console.log('Preview resume contracts passed: local/shared prefixes, repeated checkpoints, scoped resets and rebuilt text/thinking');
  process.exit(0);
}
if(process.argv[3]==='minimal') {
  const descendants=node=>[node,...node.children.flatMap(descendants)];
  assert.ok(!descendants(node('conversation')).some(item=>item.tagName==='BUTTON' && ['Details','Model requests'].includes(item.textContent)),'Default turns have no duplicate diagnostic navigation');
  assert.equal(node('native-mode').className.includes('active'),false);assert.equal(document.getElementById('composer-options'),null);
  const storedThinking='  thought\n<literal>  ';
  const a=timeline('a').items[0],b={...a,execution_id:'a-two',created_at:'2026-01-02T00:00:00Z',user_input:'second',items:[{item_kind:'thinking',content:storedThinking},...a.items]};
  timelineOverrides.set('a',{items:[a,b],next_cursor:null});executions.set('a-two',info('a-two','a'));
  await select('#session=a');await node('inspector-toggle').click();
  assert.ok(descendants(node('conversation')).some(item=>item.tagName==='PRE' && item.textContent===storedThinking));
  assert.equal(node('detail-turn').value,'a-two');assert.deepEqual(node('detail-turn').children.map(item=>item.value),['a-run','a-two']);
  node('detail-turn').value='a-run';await node('detail-turn').onchange();assert.match(node('execution-meta').textContent,/a-run/);
  const records=[{execution_id:'a-run',step_event_seq:9,payload:{kind:'TOOL_CALL',tool_name:'search',agent_run_seq:3,step_index:2,call_id:'call-a',child_execution_id:'child-run',status:'SUCCEEDED',duration_ns:2000000,duration_ms:2}},{execution_id:'child-run',step_event_seq:1,payload:{kind:'MODEL_RESPONSE',agent_run_seq:1,model_request_seq:4,status:'SUCCEEDED'}}];
  detailResponses.set('/api/executions/a-run/trace',url=>({items:url.searchParams.has('cursor')?[{execution_id:'a-run',step_event_seq:11,payload:{kind:'TOOL_RETURN',tool_name:'search'}}]:records,next_cursor:url.searchParams.has('cursor')?null:'trace-more'}));
  await tab('trace').click();
  const rows=()=>node('inspector-content').children.filter(item=>item.className==='trace-item');
  assert.deepEqual(rows().map(item=>item.children[0].textContent.match(/^#\d+/)[0]),['#9','#1'],'API order is preserved across execution identities');
  assert.ok(rows().every(item=>item.children.length===1),'Trace shows compact rows until an event is selected');
  rows()[0].children[0].focus();await rows()[0].children[0].click();assert.equal(document.activeElement.dataset.requestFocus,'trace:a-run:9');
  assert.match(rows()[0].textContent,/a-run.*run 3.*step 2/);assert.match(rows()[0].textContent,/Open subagent/);assert.match(rows()[0].textContent,/Original event record/);
  const beforePaging=calls.length;await node('detail-more').click();assert.equal(calls[beforePaging].query.cursor,'trace-more');
  assert.equal(rows()[0].children[0].getAttribute('aria-expanded'),'true');assert.equal(document.activeElement.dataset.requestFocus,'trace:a-run:9');assert.equal(rows().length,3);
  rows()[1].children[0].focus();await rows()[1].children[0].click();assert.equal(rows()[0].children.length,1);assert.equal(rows()[1].children[0].getAttribute('aria-expanded'),'true');
  await rows()[0].children[0].click();executions.set('child-run',{...info('child-run','a'),parent_execution_id:'a-run'});
  const childRead=deferred('GET /api/executions/child-run'),openingChild=descendants(rows()[0]).find(item=>item.tagName==='BUTTON' && item.textContent==='Open subagent').click();await childRead.requested;
  assert.equal(node('detail-turn').value,'child-run','Pending child read names its target immediately');
  childRead.reject(new Error('Child unavailable'));await openingChild;assert.equal(node('detail-turn').value,'child-run');
  node('detail-turn').value='a-run';await node('detail-turn').onchange();await rows()[0].children[0].click();
  await descendants(rows()[0]).find(item=>item.tagName==='BUTTON' && item.textContent==='Open subagent').click();
  assert.match(node('execution-meta').textContent,/child-run/);assert.equal(node('detail-turn').value,'child-run');assert.match(node('detail-turn').children.at(-1).textContent,/Execution child-run/);
  await descendants(node('execution-meta')).find(item=>item.tagName==='BUTTON' && item.textContent==='↑ Parent execution').click();assert.equal(node('detail-turn').value,'a-run');
  node('run-actions').open=true;await node('activity-mode').click();assert.equal(node('run-actions').open,false);assert.equal(node('conversation-column').hidden,true);assert.ok(node('inspector').className.includes('execution-page'));assert.equal(node('detail-view').value,'trace');assert.equal(rows().length,2);node('inspector-close').click();assert.equal(node('conversation-column').hidden,false);assert.equal(document.activeElement,node('activity-mode'));await openOriginal(false);assert.equal(node('request-turn').value,'a-run');assert.equal(document.activeElement,node('native-mode'));node('chat-mode').click();assert.equal(document.activeElement,node('prompt'));
  console.log('Minimal navigation contracts passed: one entry, explicit turn identity, original Trace order, single selected event, paging/focus, real child/parent and full-width return');process.exit(0);
}
if(process.argv[3]==='details') {
  executions.set('a-run',{...info('a-run'),usage:{logical_requests:2,input_tokens:20,output_tokens:5,cache_read_tokens:0,cache_write_tokens:0,unknown_usage_requests:1}});
  await select('#session=a');node('inspector-toggle').click();await until('default original request details',()=>node('inspector-content').textContent.includes('No records'));
  assert.equal(node('detail-view').value,'models');assert.match(node('execution-meta').textContent,/SUCCEEDED/);assert.match(node('execution-meta').textContent,/1.000 s/);assert.match(node('execution-meta').textContent,/2 requests.*20 in.*5 out.*1 usage unknown/);
  assert.equal(node('session-details').hidden,true);assert.equal(node('recovery-controls').hidden,true);assert.equal(node('detail-attention').hidden,true);
  assert.ok(!calls.some(call=>call.key.endsWith('/history') || call.key.endsWith('/recovery')),'Opening default Details does not fetch diagnostics or recovery');
  node('run-actions').open=true;node('run-actions').onkeydown({key:'Escape'});assert.equal(node('run-actions').open,false);assert.equal(document.activeElement,node('run-actions-toggle'));
  await detail('overview',/Execution metadata/);assert.equal(node('session-details').hidden,false);assert.equal(node('detail-view').value,'overview');
  executions.set('orphan',{...info('orphan','a'),status:'RECOVERY_REQUIRED',terminal_at:null,error_code:'TOOL_EFFECT_OUTCOME_UNKNOWN'});sessions.get('a').active_execution_id='orphan';streamBlocks.set('orphan',{});
  await select('#session=a&execution=orphan');assert.equal(node('detail-attention').hidden,false);assert.equal(node('detail-recovery').hidden,false);assert.match(node('detail-attention-text').textContent,/RECOVERY REQUIRED.*TOOL_EFFECT_OUTCOME_UNKNOWN/);assert.match(node('execution-meta').textContent,/Duration unavailable/);assert.doesNotMatch(node('execution-meta').textContent,/In progress/);
  await node('detail-recovery').click();assert.equal(node('detail-view').value,'recovery');assert.equal(node('recovery-controls').hidden,false);assert.equal(node('resume-run').disabled,false);assert.equal(node('end-stopped').disabled,false);
  const posts=calls.filter(call=>call.method==='POST').length;globalThis.confirm=()=>false;await node('resume-run').click();await node('end-stopped').click();assert.equal(calls.filter(call=>call.method==='POST').length,posts,'Dismissed Resume/End confirmations have no side effects');globalThis.confirm=()=>true;
  executions.set('a-run',{...info('a-run'),status:'FAILED',error_code:'MODEL_ERROR'});await select('#session=a&execution=a-run');
  assert.equal(node('inspector-active-stop').hidden,false);assert.equal(node('stop-run').hidden,true);assert.match(node('detail-attention-text').textContent,/Failed.*MODEL_ERROR/);assert.equal(node('detail-recovery').hidden,true);assert.equal(node('retry').disabled,false);
  node('run-actions').open=true;await select('#session=b');assert.equal(node('run-actions').open,false,'Changing selected run closes its actions menu');assert.equal(node('detail-attention').hidden,true);
  node('run-actions').open=true;await select('#session=a&execution=a-run');assert.equal(node('run-actions').open,false,'Explicit session/execution navigation closes the previous target actions menu');
  node('run-actions').open=true;await select('#view=executions&execution=a-run');assert.equal(node('run-actions').open,false,'Same execution navigation into the independent browser closes the prior view action menu');await detail('overview',/Execution metadata/);assert.equal(node('session-details').hidden,true,'Standalone execution inspection cannot expose the previous conversation metadata');
  await select('#session=b&execution=a-run');assert.equal(node('session-details').hidden,true,'Another execution session is not the surrounding conversation');
  await select('#session=a&execution=orphan');await tab('recovery').click();
  const recoveryReply=deferred('POST /api/executions/orphan/recover'),recovering=node('resume-run').click();await recoveryReply.requested;
  node('inspector-close').click();assert.equal(node('inspector').hidden,true,'Close takes effect while Resume is pending');
  executions.get('orphan').status='STARTED';recoveryReply({execution_id:'orphan'},202);await recovering;await hashChanged;
  assert.equal(node('inspector').hidden,true,'Completing same-execution Resume must not reopen closed details');
  streamBlocks.get('orphan').controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:'orphan',depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:'resumed after close'}}}})+'\n\n'));
  await until('resumed output with details closed',()=>node('live').textContent.includes('resumed after close'));assert.equal(node('send').type,'button');
  await tab('recovery').click();const lateRecovery=deferred('POST /api/executions/orphan/recover'),lateRecovering=node('resume-run').click();await lateRecovery.requested;
  await select('#session=b');const beforeLate=calls.length;lateRecovery({execution_id:'orphan'},202);await lateRecovering;
  assert.equal(node('conversation-title').textContent,'Beta');assert.ok(!calls.slice(beforeLate).some(call=>call.key.includes('/orphan')),'Late Resume does not refresh a newer conversation selection');
  await select('#view=executions&execution=orphan');await tab('recovery').click();const standaloneHash=location.hash;
  const standaloneReply=deferred('POST /api/executions/orphan/recover'),standaloneRecovering=node('resume-run').click();await standaloneReply.requested;standaloneReply({execution_id:'orphan'},202);await standaloneRecovering;await hashChanged;
  assert.equal(location.hash,standaloneHash,'Same-execution Resume preserves standalone execution browsing');assert.equal(node('conversation-column').hidden,true);assert.equal(node('inspector').hidden,false);assert.match(node('execution-meta').textContent,/orphan/);
  console.log('Details contracts passed: compact default source, summary, metadata, explicit recovery, confirmations, selected/active actions and menu focus');process.exit(0);
}
if(process.argv[3]==='guided') {
  const descendants=node=>[node,...node.children.flatMap(descendants)];
  assert.equal(node('conversation-heading').hidden,false);assert.equal(node('page-heading').hidden,true);
  assert.equal(node('inspector').hidden,true);assert.ok(!calls.some(call=>call.key.endsWith('/history')),'SDK records stay opt-in');
  assert.equal(calls.filter(call=>call.key.endsWith('/models')).length,0,'Default conversation does not fetch original or SDK request bodies');
  const source='{ "messages": [{"role":"system","content":"actual instructions first"},{"role":"system","content":"actual system second"}],"untouched":9007199254740993 }';
  const original={execution_id:'a-run',agent_run_seq:1,model_request_seq:1,purpose:'agent',status:'SUCCEEDED',model:{},client_requests_included:true,client_requests:[{api:'openai.chat.completions',body:Buffer.from(source).toString('base64'),body_encoding:'base64',response:null}]};
  const instructions={execution_id:'a-run',message_seq:1,agent_run_seq:1,part_index:null,
    item_kind:'instructions',content:'Independent SDK instructions'};
  const systems=['First SDK system part','Second SDK system part'].map((content,part_index)=>
    ({...instructions,part_index,item_kind:'system',content}));
  const user={...instructions,part_index:2,item_kind:'user',content:'Original SDK user part'};
  const independent={...instructions,execution_id:'child',content:'Independent child instructions'};
  const other={...systems[0],agent_run_seq:2,content:'Other SDK run system part'};
  detailResponses.set('/api/executions/a-run/history',url=>url.searchParams.has('cursor')
    ? {items:[...systems,user,independent,other],next_cursor:null}
    : {items:[instructions],next_cursor:'sdk-history-next'});
  detailResponses.set('/api/executions/a-run/models',{items:[original],next_cursor:null});
  await detail('history',/Independent SDK instructions/);
  const historyContents=()=>node('inspector-content').children.filter(item=>item.classList &&
    item.className.split(' ').includes('detail-card')).map(item=>item.children.find(child=>child.tagName==='PRE').textContent);
  assert.deepEqual(historyContents(),[instructions.content]);
  await node('detail-more').click();
  assert.deepEqual(historyContents(),[...systems.map(item=>item.content),instructions.content,user.content,
    independent.content,other.content],'SDK display groups only system parts of the same request before its instructions');
  assert.equal(node('detail-view').value,'history');
  assert.match(node('inspector-content').textContent,/not outbound messages/);assert.match(node('inspector-content').textContent,/Display order is not client message order/);
  assert.match(node('inspector-content').textContent,/SDK instructions field/);assert.match(node('inspector-content').textContent,/field metadata/);assert.match(node('inspector-content').textContent,/SDK system part/);
  assert.doesNotMatch(node('inspector-content').textContent,/Message 1/);
  for(const value of [instructions.content,...systems.map(item=>item.content)])assert.ok(descendants(node('inspector-content')).some(item=>item.tagName==='PRE' && item.textContent===value),'SDK field and part content remain unchanged');
  await descendants(node('inspector-content')).find(item=>item.tagName==='BUTTON' && item.textContent==='View model messages').click();
  await descendants(node('inspector-content')).find(item=>item.tagName==='BUTTON' && item.textContent==='Original HTTP diagnostics').click();
  assert.deepEqual(descendants(node('inspector-content')).filter(item=>item.className==='native-text').map(item=>item.textContent),['actual instructions first','actual system second'],'Readable rows follow captured array order, never SDK projection order');
  await descendants(node('inspector-content')).find(item=>item.tagName==='BUTTON' && item.textContent==='View raw').click();
  assert.ok(descendants(node('inspector-content')).some(item=>item.tagName==='PRE' && item.textContent===source),'Raw remains exact after readable projection');
  assert.doesNotMatch(node('inspector-content').textContent,/Independent SDK instructions/);
  node('inspector-close').click();await openOriginal();await until('independent model request mode',()=>node('conversation').textContent.includes('actual instructions first'));
  assert.equal(node('request-context').hidden,false);assert.equal(node('request-turn').value,'a-run');
  assert.doesNotMatch(node('conversation').textContent,/a question|a answer/,'Request mode does not interleave conversation turns with full outbound arrays');
  const request=descendants(node('conversation')).find(item=>item.dataset.requestFocus==='reader:selection');request.focus();
  await descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Refresh requests').click();
  assert.equal(descendants(node('conversation')).find(item=>item.dataset.requestFocus==='reader:selection').value,'a-run:1:1:0','Refreshing source preserves selected request');
  assert.equal(document.activeElement?.dataset.requestFocus,'reader:selection','Source refresh preserves keyboard focus on the request selector');
  await detail('models',/actual instructions first/);assert.equal(node('composer').hidden,false,'Opening diagnostics from reader restores coherent conversation layout');assert.equal(node('send').hidden,false);assert.equal(node('conversation-column').className.includes('reading'),false);await openOriginal();
  assert.ok(descendants(node('conversation')).some(item=>item.tagName==='PRE' && item.textContent===source),'Changing the reading surface retains the same authoritative body and selection');
  timelineOverrides.set('a',{items:[...timeline('a').items,{...timeline('a').items[0],execution_id:'a-two',user_input:'Second question'}],next_cursor:null});
  await select('#session=a&execution=a-run');await openOriginal();
  networkFailures.add('GET /api/executions/a-two');node('request-turn').value='a-two';await node('request-turn').onchange();
  assert.equal(node('request-turn').value,'a-two');assert.match(node('conversation').textContent,/Runtime read unavailable/);
  assert.doesNotMatch(node('conversation').textContent,/actual instructions first/,'Failed turn selection cannot retain another turn original bytes');
  assert.ok(!descendants(node('conversation')).some(item=>item.tagName==='BUTTON' && item.textContent==='Download original bytes'));
  networkFailures.clear();await select('#session=a&execution=a-run');
  node('chat-mode').click();assert.equal(node('composer').hidden,false);assert.equal(node('send').hidden,false);assert.match(node('conversation').textContent,/a answer/);assert.equal(node('request-context')?.hidden ?? true,true);
  await detail('transcript',/SDK text excerpts only/);assert.match(node('inspector-content').textContent,/System, instructions, tools/);
  node('new-session').click();assert.equal(document.activeElement,node('create-session'));assert.equal(node('new-options').open,false);
  node('new-dialog').close();await openOriginal();node('new-session').click();node('new-title').value='Fresh chat';
  const creation=deferred('POST /api/sessions'),creating=node('new-form').requestSubmit();await creation.requested;
  const createdId=calls.findLast(call=>call.method==='POST' && call.key==='/api/sessions').body.session_id;
  sessions.set(createdId,{session_id:createdId,agent_id:'default',status:'OPEN',revision:0,history_quality:'complete',metadata:{title:'Fresh chat'}});timelineOverrides.set(createdId,{items:[],next_cursor:null});
  creation({session_id:createdId});await creating;await until('fresh conversation composer focus',()=>node('conversation-title').textContent==='Fresh chat' && document.activeElement===node('prompt'));
  assert.equal(node('native-mode').className.includes('active'),false,'A new conversation always starts in chat, even after inspecting original requests');
  node('menu').click();assert.equal(node('menu').getAttribute('aria-expanded'),'true');
  node('sidebar-close').click();assert.equal(node('menu').getAttribute('aria-expanded'),'false');assert.equal(document.activeElement,node('menu'));
  node('menu').click();view('metrics').click();await hashChanged;assert.equal(node('menu').getAttribute('aria-expanded'),'false');
  node('menu').click();await Promise.all(handlers.get('keydown').map(handler=>handler({key:'Escape'})));assert.equal(node('menu').getAttribute('aria-expanded'),'false');assert.equal(document.activeElement,node('menu'));
  console.log('Guided conversation contracts passed: default chat, independent original requests, unchanged bytes, SDK field/part provenance and discoverable controls');process.exit(0);
}
if(process.argv[3]==='native') {
  node('conversation').scrollTop=700;await openOriginal();assert.equal(node('conversation').scrollTop,0,'Original inputs open at the first message instead of chat bottom');await until('original request reading mode',()=>node('conversation').textContent.includes('Refresh requests'));
  const descendants=node=>[node,...node.children.flatMap(descendants)];
  const clickText=label=>descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent===label).click();
  const bytes=value=>({body:Buffer.from(value).toString('base64'),body_encoding:'base64'});
  const messages=[{role:'developer',content:'<script>native only</script>',unknown:{preserve:null}},{role:'assistant',content:'',tool_calls:[{id:'call',function:{name:'read',arguments:'{"x":1}'}}]},{role:'tool',tool_call_id:'call',content:[{type:'text',text:'result'},{type:'image_url',image_url:{url:'https://invalid.example/pixel.png'}},{type:'unrecognized',value:17},{type:'text',text:'last block'}]},{role:'future-role',content:null,unknown_member:{keep:true}},{role:'user',content:[]},{role:'assistant'}];
  const source=JSON.stringify({messages,extra_body_field:{arbitrary:true}}).slice(0,-1)+',"large_integer":9007199254740993,"duplicate":1,"duplicate":2}';
  const responseText='data: {"choices":[{"delta":{"role":"assistant","content":"<img src=x onerror=alert(1)>"}}]}\n\n';
  const item={execution_id:'a-run',agent_run_seq:1,depth:0,model_request_seq:1,purpose:'agent',status:'CANCELLED',step_index:4,output_retry_index:2,started_at:'2026-01-01T00:00:00Z',finished_at:'2026-01-01T00:00:01Z',duration_ns:1000000000,duration_ms:1000,usage:{input_tokens:41,output_tokens:7,cache_read_tokens:3,cache_write_tokens:2},model:{},content_included:false,request:{instructions:['DO NOT SYNTHESIZE SYSTEM']},client_requests_included:true,client_requests:[
    {api:'openai.chat.completions',...bytes(source),response:{...bytes('{"error":"retry"}'),status_code:429,format:'json',content_encoding:null,complete:true}},
    {api:'openai.chat.completions',...bytes(source),response:{...bytes(responseText),status_code:200,format:'sse',content_encoding:null,complete:false}},
  ]};
  detailResponses.set('/api/executions/a-run/models',{items:[item],next_cursor:'raw-next'});
  await clickText('Refresh requests');
  assert.deepEqual(descendants(node('conversation')).filter(value=>value.className==='native-role').map(value=>value.textContent),['0developer','1assistant','2tool','3future-role','4user','5assistant']);assert.match(node('conversation').textContent,/content field absent/);assert.match(node('conversation').textContent,/content: empty array/);assert.match(node('conversation').textContent,/\"unknown_member\":\{\"keep\":true\}/);const blocks=descendants(node('conversation')).filter(value=>value.className==='native-block');assert.deepEqual(blocks.map(value=>value.children[0].textContent),['content[0] · text','content[1] · image_url','content[2] · unrecognized','content[3] · text']);assert.match(blocks[1].textContent,/https:\/\/invalid.example\/pixel.png/);assert.equal(descendants(node('conversation')).filter(value=>['IMG','IFRAME','VIDEO','AUDIO'].includes(value.tagName)).length,0,'Inspecting captured media never creates a remote loader');
  assert.match(node('conversation').textContent,/content: empty string/);assert.ok(descendants(node('conversation')).some(value=>value.className==='native-tool-heading' && value.textContent.startsWith('readcall')));assert.match(node('conversation').textContent,/tool_calls\[0\]/);assert.ok(descendants(node('conversation')).some(value=>value.tagName==='PRE' && value.textContent==='\{\"x\":1\}'),'Tool arguments remain the exact captured string');
  const messageFields=()=>descendants(node('conversation')).find(value=>value.children[0]?.dataset.requestFocus==='a-run:1:1:0:message:0:0');
  assert.match(messageFields().textContent,/\"unknown\":\{\"preserve\":null\}/);messageFields().open=true;messageFields().ontoggle();messageFields().children[0].focus();await clickText('Refresh requests');assert.equal(messageFields().open,true);assert.equal(document.activeElement.dataset.requestFocus,'a-run:1:1:0:message:0:0','Field disclosure and focus survive an unrelated refresh');
  await clickText('View raw');
  assert.ok(descendants(node('conversation')).some(value=>value.tagName==='PRE' && value.textContent===source),'Exact source retains large integers, duplicate keys, empty content, roles and all native fields');
  assert.match(node('conversation').textContent,/\"large_integer\":9007199254740993,\"duplicate\":1,\"duplicate\":2/);
  assert.match(node('conversation').textContent,/Request details/);assert.match(node('conversation').textContent,/41 in.*7 out.*3 cache read.*2 cache write/);assert.match(node('conversation').textContent,/\"input_tokens\": 41/);
  assert.match(node('conversation').textContent,/\"step_index\": 4/);assert.match(node('conversation').textContent,/\"output_retry_index\": 2/);assert.match(node('conversation').textContent,/\"duration_ns\": 1000000000/);
  assert.match(node('conversation').textContent,/HTTP 429 · body EOF observed/);
  const picker=()=>descendants(node('conversation')).find(value=>value.dataset.requestFocus==='reader:selection');
  const pick=async key=>{const select=picker();select.focus();select.value=key;await select.onchange();};
  assert.deepEqual(picker().children.map(value=>value.value),['a-run:1:1:0','a-run:1:1:1'],'Actual attempts retain original order in a flat selector');
  assert.equal(node('request-turn').parentElement,picker().parentElement,'Turn and request use one toolbar');
  assert.equal(node('request-turn').children[0].textContent,'Turn 1');assert.match(node('request-turn').children[0].getAttribute('aria-label'),/a-run/);assert.match(node('request-turn').title,/SUCCEEDED.*a-run/,'Compact turn labels retain the full identity and state in the control description');
  const menu=()=>descendants(node('conversation')).find(value=>value.className==='native-tools');
  menu().open=true;menu().ontoggle();menu().onkeydown({key:'Escape'});assert.equal(menu().open,false);assert.equal(document.activeElement.dataset.requestFocus,'reader:tools');
  const infoPanel=()=>descendants(node('conversation')).find(value=>value.className==='native-envelope native-info');
  assert.equal(infoPanel().hidden,true,'Technical identity starts out of the reading path');
  await clickText('Inspect request');assert.equal(infoPanel().hidden,false);assert.equal(infoPanel().open,true);assert.match(infoPanel().textContent,/Provider-server receipt is not observable/);assert.match(infoPanel().textContent,/41 in.*7 out/);assert.equal(document.activeElement.dataset.requestFocus,'reader:tools');
  infoPanel().children[0].focus();infoPanel().open=false;infoPanel().ontoggle();assert.equal(infoPanel().hidden,true);assert.equal(document.activeElement.dataset.requestFocus,'reader:tools','Closing Info returns focus to its visible trigger');await clickText('Refresh requests');assert.equal(document.activeElement.dataset.requestFocus,'reader:tools');
  menu().open=true;menu().ontoggle();
  await pick('a-run:1:1:1');assert.equal(menu().open,false,'Selecting another attempt closes request tools');assert.match(node('conversation').textContent,/HTTP 200 · SSE terminal unknown/);assert.match(node('conversation').textContent,/<img src=x onerror=alert\(1\)>/);
  assert.doesNotMatch(node('conversation').textContent,/DO NOT SYNTHESIZE SYSTEM/);
  await clickText('Refresh requests');assert.equal(picker().value,'a-run:1:1:1');assert.equal(document.activeElement.dataset.requestFocus,'reader:selection');
  const responsePanel=()=>descendants(node('conversation')).find(value=>value.className==='native-response');responsePanel().open=true;responsePanel().ontoggle();responsePanel().children[0].focus();await clickText('Refresh requests');assert.equal(responsePanel().open,true,'Refreshing capture retains the expanded response');assert.equal(document.activeElement.dataset.requestFocus,'a-run:1:1:1:response','Response summary focus survives capture refresh');const metadataPanel=()=>descendants(node('conversation')).find(value=>value.children[0]?.dataset.requestFocus==='a-run:1:1:metadata');metadataPanel().open=true;metadataPanel().ontoggle();await clickText('Read messages');assert.equal(metadataPanel().open,true,'Raw/readable switching retains request metadata disclosure');await clickText('View raw');
  assert.ok(descendants(node('conversation')).filter(value=>value.tagName==='PRE').every(value=>!value.innerHTML),'Source and readable content use text nodes, never HTML rendering');
  let download;URL.createObjectURL=blob=>{download=blob;return 'blob:test';};URL.revokeObjectURL=()=>{};
  await clickText('Download bytes');assert.equal(await download.text(),source);
  const beforeInspector=calls.filter(call=>call.key==='/api/executions/a-run/models').length;await detail('models',/Read messages/);
  assert.equal(calls.filter(call=>call.key==='/api/executions/a-run/models').length,beforeInspector,'Opening the original inspector reuses the visible timeline body page');await tab('overview').click();assert.equal(node('inspector-content').className.includes('native-reader'),false,'Non-request details clear reader layout');await openOriginal();
  networkFailures.add('GET /api/executions/a-run/models');
  await clickText('Load more requests');
  assert.match(node('conversation').textContent,/Runtime read unavailable/);
  assert.ok(descendants(node('conversation')).some(item=>item.tagName==='PRE' && item.textContent===source),'Failed paging preserves loaded content');
  assert.ok(descendants(node('conversation')).some(item=>item.tagName==='BUTTON' && item.textContent==='Load more requests'),'Failed paging retains its retry cursor');
  networkFailures.clear();
  const next=deferred('GET /api/executions/a-run/models'),before=calls.length;
  const moreButton=descendants(node('conversation')).find(item=>item.tagName==='BUTTON' && item.textContent==='Load more requests');
  const more=moreButton.click();moreButton.click();await next.requested;
  assert.equal(calls.slice(before).filter(call=>call.query.cursor==='raw-next').length,1);
  next({items:[{...item,model_request_seq:2,client_requests:null},{...item,model_request_seq:3,client_requests:[]}],next_cursor:null});
  await more;
  await pick('a-run:1:2:unavailable');assert.match(node('conversation').textContent,/were not recorded/);
  await pick('a-run:1:3:unavailable');assert.match(node('conversation').textContent,/No supported client dispatch/);
  await pick('a-run:1:2:unavailable');detailResponses.set('/api/executions/a-run/models',{items:[{...item,model_request_seq:2}],next_cursor:null});await clickText('Refresh requests');assert.equal(picker().value,'a-run:1:2:0','A selected unavailable request becomes its own captured attempt, never another request');
  const stale=deferred('GET /api/executions/a-run/models'),staleRefresh=clickText('Refresh requests');await stale.requested;
  await select('#session=b');
  stale({items:[item],next_cursor:null});await staleRefresh;assert.equal(node('composer').hidden,true,'Switching conversations in reader mode keeps the composer hidden');assert.equal(node('reader-stop').parentElement,node('reader-actions'));
  assert.doesNotMatch(node('conversation').textContent,/native only/);
  assert.ok(calls.filter(call=>call.key.endsWith('/models')).every(call=>call.query.include_client_requests==='true' && !call.query.include_content || call.query.include_content==='true' && !call.query.include_client_requests));
  const id='native-live',path=`/api/executions/${id}/models`;
  sessions.get('a').active_execution_id=id;executions.set(id,{...info(id,'a'),status:'STARTED'});streamBlocks.set(id,{});
  const completed=seq=>({...item,execution_id:id,model_request_seq:seq,purpose:seq===22?'compaction':'agent',status:'SUCCEEDED'});
  detailResponses.set(path,url=>url.searchParams.has('model_request_seq')?{items:[completed(Number(url.searchParams.get('model_request_seq')))],next_cursor:null}:url.searchParams.has('cursor')?{items:Array.from({length:10},(_,i)=>completed(i+11)),next_cursor:null}:{items:Array.from({length:10},(_,i)=>completed(i+1)),next_cursor:'live-next'});
  await select('#session=a');
  const controller=streamBlocks.get(id).controller;assert.ok(controller);
  const emit=value=>controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify(value)+'\n\n'));
  const projection=(seq,status)=>({type:'model',item:{item:{...completed(seq),status,client_requests:null},visibility:'durable_history'}});
  const exactPath=`/api/executions/${id}/models-exact`;
  detailResponses.set(exactPath,url=>({items:url.searchParams.getAll('identity').map(value=>completed(Number(value.split(':')[1])))}));
  const bodyCalls=()=>calls.filter(call=>call.key===path || call.key===exactPath),bodyReads=()=>bodyCalls().length;
  // Negative timer assertions must span the 60 ms original-body debounce.
  const waitNativeRefresh=()=>new Promise(resolve=>setTimeout(resolve,80));
  emit(projection(20,'SUCCEEDED'));await until('completed original request 20',()=>node('conversation').textContent.includes('Request 20 · Attempt'));
  const oldPage=deferred(`GET ${path}`),oldPaging=clickText('Load more requests');await oldPage.requested;
  oldPage({items:[...Array.from({length:9},(_,i)=>completed(i+11)),{...completed(20),status:'RUNNING',client_requests:null}],next_cursor:null});await oldPaging;
  assert.deepEqual([...new Set(picker().children.map(value=>Number(value.textContent.split(' ')[1])))],Array.from({length:20},(_,i)=>i+1),'Later paging retains logical request order after a newer point read');
  assert.match(node('conversation').textContent,/Request 20 · Attempt/);await pick('native-live:1:20:0');assert.match(infoPanel().textContent,/\"status\": \"SUCCEEDED\"/);assert.doesNotMatch(infoPanel().textContent,/RUNNING/,'A stale running page cannot replace completed request metadata or its captured attempts');
  const beforeReplay=bodyReads();emit(projection(1,'SUCCEEDED'));await waitNativeRefresh();assert.equal(bodyReads(),beforeReplay,'Initial observation replay reuses already-loaded terminal originals');
  const beforeDeltas=bodyReads();emit(projection(21,'RUNNING'));
  for(let i=0;i<4;i++)emit({type:'event',item:{execution_id:id,depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:i?'!':'**live**'}}}});
  await until('live token batch',()=>node('live').textContent.includes('live!!!'));await waitNativeRefresh();assert.equal(bodyReads(),beforeDeltas,'Tokens and RUNNING metadata never read original bodies');
  assert.match(node('live').textContent,/LIVE RESPONSE · incomplete SDK display/);assert.match(node('live').textContent,/live!!!/);
  assert.ok(descendants(node('live')).some(value=>value.innerHTML.includes('<strong>live</strong>')),'Live Markdown remains visible in original mode');
  emit(projection(21,'SUCCEEDED'));emit(projection(22,'SUCCEEDED'));emit(projection(21,'SUCCEEDED'));await until('completed original requests 21 and 22',()=>node('conversation').textContent.includes('Request 21 · Attempt') && node('conversation').textContent.includes('Request 22 · Attempt'));
  assert.equal(bodyReads(),beforeDeltas+1,'Distinct completions share one exact batch and coalesce replays');
  assert.ok(bodyCalls().slice(beforeDeltas).every(call=>call.query.identities.length===2 && call.query.identities.every(value=>['1:21','1:22'].includes(value))),'Completion never rereads previous history pages');
  assert.match(node('conversation').textContent,/Request 19 · Attempt/);assert.match(node('conversation').textContent,/Request 22 · Attempt/);await pick('native-live:1:22:0');assert.match(node('conversation').textContent,/compaction/);assert.match(node('execution-meta').textContent,/STARTED/);
  emit(projection(21,'SUCCEEDED'));await waitNativeRefresh();assert.equal(bodyReads(),beforeDeltas+1,'Replayed completion does not reread bodies');
  networkFailures.add(`GET ${path}`);await clickText('Refresh requests');
  assert.match(node('conversation').textContent,/Request 19 · Attempt/);assert.match(node('conversation').textContent,/Request 22 · Attempt/);assert.match(node('conversation').textContent,/Runtime read unavailable/);
  networkFailures.clear();
  const loading=deferred(`GET ${path}`),loadingRefresh=clickText('Refresh requests');await loading.requested;emit(projection(23,'SUCCEEDED'));await until('completion during a body read',()=>node('inspector-content').textContent.includes('Request 23 · SUCCEEDED'));
  loading({items:Array.from({length:10},(_,i)=>completed(i+1)),next_cursor:'live-next'});await loadingRefresh;await until('original body for queued completion',()=>node('conversation').textContent.includes('Request 23 · Attempt'));
  assert.match(node('conversation').textContent,/Request 19 · Attempt/);assert.match(node('conversation').textContent,/Request 23 · Attempt/);
  assert.equal(bodyCalls().filter(call=>call.query.identities.includes('1:23')).length,1,'Completion during a body read refreshes its request once after paging finishes');
  const beforeHidden=bodyReads();emit(projection(24,'SUCCEEDED'));await until('completion queued before hiding original view',()=>node('inspector-content').textContent.includes('Request 24 · SUCCEEDED'));node('chat-mode').click();await waitNativeRefresh();
  assert.equal(bodyReads(),beforeHidden,'A queued refresh cannot read bodies after the original view is hidden');
  openOriginal();await until('original body after reopening original view',()=>node('conversation').textContent.includes('Request 24 · Attempt'));assert.equal(bodyReads(),beforeHidden+1);assert.match(node('conversation').textContent,/Request 24 · Attempt/);
  networkFailures.add(`GET ${exactPath}`);emit(projection(25,'SUCCEEDED'));await until('failed original point read',()=>node('conversation').textContent.includes('request 25: Runtime read unavailable'));
  assert.match(node('conversation').textContent,/Request 24 · Attempt/);const failedReads=bodyReads();await waitNativeRefresh();assert.equal(bodyReads(),failedReads,'Failed point reads do not retry in a loop');
  networkFailures.clear();await clickText('Refresh requests');await until('retried original point read',()=>node('conversation').textContent.includes('Request 25 · Attempt'));assert.match(node('conversation').textContent,/Request 25 · Attempt/);
  const child={...completed(1),execution_id:'native-child'};
  detailResponses.set('/api/executions/native-child/models-exact',{items:[child],next_cursor:null});
  emit({type:'model',item:{item:{...child,client_requests:null},visibility:'durable_history'}});await until('child original body',()=>descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='native-child:1:1:0'));
  assert.ok(calls.some(call=>call.key==='/api/executions/native-child/models-exact' && call.query.identities.includes('1:1')),'Child completion reads its actual execution identity');
  assert.ok(descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='native-live:1:1:0'));
  assert.ok(descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='native-child:1:1:0'));await pick('native-child:1:1:0');assert.ok(descendants(node('conversation')).some(value=>value.tagName==='BUTTON' && value.textContent==='Open subagent'),'Child navigation stays available on its selected request');
  const deniedChild={...completed(1),execution_id:'denied-child'},deniedPath='/api/executions/denied-child/models-exact';
  detailResponses.set(deniedPath,()=>response({error_code:'AUTHORIZATION_DENIED'},403));
  const corruptChild={...completed(1),execution_id:'corrupt-child'},corruptPath='/api/executions/corrupt-child/models-exact';
  detailResponses.set(corruptPath,()=>response({error_code:'STORAGE_INTEGRITY_ERROR'},500));
  const readyChild={...child,model_request_seq:2};detailResponses.set('/api/executions/native-child/models-exact',{items:[readyChild],next_cursor:null});
  emit({type:'model',item:{item:{...deniedChild,client_requests:null},visibility:'durable_history'}});
  emit({type:'model',item:{item:{...corruptChild,client_requests:null},visibility:'durable_history'}});
  emit({type:'model',item:{item:{...readyChild,client_requests:null},visibility:'durable_history'}});
  emit(projection(26,'SUCCEEDED'));await until('root completion after failed child reads',()=>node('conversation').textContent.includes('Request 26 · Attempt'));
  assert.match(node('conversation').textContent,/Request 26 · Attempt/,'One failed child body read cannot block another completed root request');
  assert.match(node('conversation').textContent,/denied-child · request 1: AUTHORIZATION_DENIED/);
  assert.match(node('conversation').textContent,/corrupt-child · request 1: STORAGE_INTEGRITY_ERROR/);
  assert.ok(descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='native-child:1:2:0'));
  const deniedReads=()=>calls.filter(call=>call.key===deniedPath).length;
  assert.equal(deniedReads(),1);emit(projection(27,'SUCCEEDED'));await until('next independent root completion',()=>node('conversation').textContent.includes('Request 27 · Attempt'));
  assert.match(node('conversation').textContent,/Request 27 · Attempt/);assert.equal(deniedReads(),1,'Unrelated completions do not automatically retry a failed body read');
  assert.match(node('conversation').textContent,/denied-child · request 1: AUTHORIZATION_DENIED/);
  detailResponses.set(deniedPath,{items:[deniedChild],next_cursor:null});detailResponses.set(corruptPath,{items:[corruptChild],next_cursor:null});
  await clickText('Refresh requests');await until('retried child original bodies',()=>descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='denied-child:1:1:0'));assert.equal(deniedReads(),2,'Explicit refresh retries the failed identity');
  assert.ok(descendants(node('conversation')).some(value=>value.tagName==='OPTION' && value.value==='denied-child:1:1:0'));
  assert.doesNotMatch(node('conversation').textContent,/AUTHORIZATION_DENIED|STORAGE_INTEGRITY_ERROR/);
  console.log('Original timeline contracts passed: native arrays, attempts, response provenance, safe text, byte download, paging and navigation');
  process.exit(0);
}
node('chat-mode').click();
assert.match(node('conversation').textContent,/a answer/);

// Progressive disclosure keeps explicit controls, focus, and authoritative ownership.
assert.equal(node('inspector').hidden,true);assert.equal(node('current-status').textContent,'Session available');
assert.equal(node('inspector-toggle').getAttribute('aria-expanded'),'false');
const beforeDetails=calls.length;node('inspector-toggle').click();
assert.equal(node('inspector').hidden,false);assert.equal(document.activeElement,node('inspector-close'));
assert.equal(node('inspector-toggle').getAttribute('aria-expanded'),'true');
assert.equal(node('detail-view').value,'models','Details opens directly to model input messages');
assert.ok(calls.slice(beforeDetails).some(call=>call.key.endsWith('/models') && call.query.include_content==='true'));
const afterDetails=calls.length;node('inspector-close').click();assert.equal(document.activeElement,node('actions-toggle'));
assert.equal(node('inspector').hidden,true);assert.equal(calls.length,afterDetails,'Closing Details does not fetch another view');
node('action-menu').open=true;node('action-menu').onkeydown({key:'Escape'});
assert.equal(node('action-menu').open,false);assert.equal(document.activeElement,node('actions-toggle'));
for(const id of ['options-toggle','composer-options','files','memory'])assert.equal(document.getElementById(id),null,`removed composer control ${id}`);
for(const id of ['planning','thinking','rename-session','fork-session','close-session','retry','fork-run','end-stopped','export','detail-more','turns-more','list-more'])assert.ok(node(id),`missing retained control ${id}`);
assert.match(html,/<details id="action-menu"[\s\S]*?id="rename-session"[\s\S]*?id="close-session"[\s\S]*?<\/details>/);
assert.match(html,/<details id="open-tools"[\s\S]*?id="open-record"[\s\S]*?<\/details>/);
assert.deepEqual(all.filter(item=>item.dataset.tab).map(item=>item.dataset.tab).sort(),['overview','history','transcript','models','sdkmodels','trace','recovery'].sort(),'All inspection functions remain reachable through the single view picker');
if(readOnly){
  for(const id of ['send','prompt','planning','thinking','new-session','retry','fork-run','end-stopped','rename-session','fork-session','close-session'])assert.equal(node(id).disabled,true,id);
  assert.equal(node('connection').hidden,false);assert.equal(node('connection').textContent,'Read-only');
  node('inspector-toggle').click();assert.equal(node('inspector').hidden,false);assert.equal(node('export').disabled,false);
  await detail('history',/History marker/);assert.match(node('inspector-content').textContent,/History marker/);
  await detail('recovery',/require an execution Runtime/);assert.match(node('inspector-content').textContent,/require an execution Runtime/);
  node('open-tools').open=true;node('open-kind').value='execution';node('open-id').value='b-run';node('open-form').requestSubmit();await hashChanged;
  assert.equal(node('inspector').hidden,false);assert.equal(node('open-record').disabled,false);
  assert.equal(calls.filter(call=>call.method==='POST').length,0);
  console.log('Read-only disclosure contracts passed');process.exit(0);
}
if(process.argv[3]==='navigation'){
  await detail('models',/No records/);node('inspector-close').click();const hiddenReads=calls.length;
  await select('#session=b');assert.equal(node('inspector').hidden,true);
  assert.ok(!calls.slice(hiddenReads).some(item=>item.key.endsWith('/models')),'A hidden inspector cannot request another execution body');
  node('inspector-toggle').click();await until('reopened original request inspector',()=>node('inspector-content').textContent.includes('No records'));assert.ok(calls.slice(hiddenReads).some(item=>item.key==='/api/executions/b-run/models' && item.query.include_content==='true'));
  node('inspector-close').click();const hiddenRefresh=calls.length;await refresh();
  assert.ok(!calls.slice(hiddenRefresh).some(item=>item.key.endsWith('/models')),'Refreshing a conversation does not refresh hidden detail bodies');
  const closedDetail=deferred('GET /api/executions/b-run/models');node('inspector-toggle').click();await closedDetail.requested;node('inspector-close').click();
  closedDetail.reject(new Error('closed detail failed'));await settle();assert.equal(node('notice').textContent,'');
  tab('overview').click();node('inspector-close').click();
  const oldMetrics=deferred('GET /api/metrics');view('metrics').click();await oldMetrics.requested;
  await select('#session=b');oldMetrics.reject(new Error('old metrics read failed'));await settle();
  assert.equal(node('notice').textContent,'','A previous page cannot replace the current conversation notice');
  const olderQuery=deferred('GET /api/metrics');view('metrics').click();await olderQuery.requested;
  delays.delete('GET /api/metrics');await node('metrics-form').requestSubmit();
  olderQuery.reject(new Error('superseded metrics query failed'));await settle();assert.equal(node('notice').textContent,'');
  const currentQuery=deferred('GET /api/metrics'),currentMetrics=node('metrics-form').requestSubmit();await currentQuery.requested;
  currentQuery.reject(new Error('current metrics query failed'));await currentMetrics;assert.match(node('notice').textContent,/current metrics query failed/);
  for(const [action,control] of [['update','rename-session'],['close','close-session'],['fork','fork-session']]){
    await select('#session=a');const oldAction=deferred(`POST /api/sessions/a/${action}`);
    const actionResult=node(control).click();await oldAction.requested;await select('#session=b');
    oldAction.reject(new Error(`old ${action} failed`));await actionResult;assert.equal(node('notice').textContent,'');
  }
  const oldRename=deferred('POST /api/sessions/b/update'),oldRenaming=node('rename-session').click();await oldRename.requested;
  const newDetail=deferred('GET /api/executions/b-run/models');tab('models').click();await newDetail.requested;
  newDetail.reject(new Error('new detail read failed'));await until('new detail error',()=>node('notice').textContent.includes('new detail read failed'));const latestNotice=node('notice').textContent;
  oldRename.reject(new Error('older rename failed'));await oldRenaming;assert.equal(node('notice').textContent,latestNotice);
  const currentRename=deferred('POST /api/sessions/b/update'),currentRenaming=node('rename-session').click();await currentRename.requested;
  currentRename.reject(new Error('current rename failed'));await currentRenaming;assert.match(node('notice').textContent,/current rename failed/);
  tab('overview').click();
  sessions.get('a').active_execution_id='page-old';executions.set('page-old',{...info('page-old','a'),status:'STARTED'});streamBlocks.set('page-old',{});
  timelineOverrides.set('a',{...timeline('a'),next_cursor:'older'});await select('#session=a');
  const oldSession=structuredClone(sessions.get('a')),olderPage=deferred('GET /api/sessions/a');
  const pageRequests=()=>calls.filter(item=>item.key==='/api/sessions/a' && item.query.cursor==='older').length;
  const paging=node('turns-more').click();node('turns-more').click();await olderPage.requested;assert.equal(pageRequests(),1);
  delays.delete('GET /api/sessions/a');executions.get('page-old').status='SUCCEEDED';sessions.get('a').active_execution_id='page-new';
  executions.set('page-new',{...info('page-new','a'),status:'STARTED'});streamBlocks.set('page-new',{});
  const oldController=streamBlocks.get('page-old').controller;
  oldController.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('page-old'))+'\n\n'));oldController.close();await until('current owner after older page request',()=>Boolean(streamBlocks.get('page-new').controller) && node('send').type==='button');
  assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');
  olderPage({session:oldSession,timeline:{items:[{...timeline('a').items[0],execution_id:'earlier-run',user_input:'Earlier question'}],next_cursor:null}});await paging;
  assert.match(node('conversation').textContent,/Earlier question/);assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');
  const newCancel=deferred('POST /api/executions/page-new/cancel'),cancelling=node('send').click();await newCancel.requested;
  assert.equal(calls.filter(item=>item.method==='POST').at(-1).key,'/api/executions/page-new/cancel');
  executions.get('page-new').status='CANCELLING';newCancel({execution_id:'page-new',cancelled:false});await cancelling;
  const currentNotice=node('notice').textContent;assert.match(currentNotice,/Cancellation requested/);
  await select('#session=a');const failedPage=deferred('GET /api/sessions/a'),failedPaging=node('turns-more').click();await failedPage.requested;
  timelineOverrides.set('b',{...timeline('b'),next_cursor:'beta-older'});await select('#session=b');
  assert.equal(node('turns-more').disabled,false,'Paging another conversation is independent');
  failedPage.reject(new Error('older page failed'));await failedPaging;assert.equal(node('notice').textContent,'');

  sessions.get('a').active_execution_id='reopen-old';executions.set('reopen-old',{...info('reopen-old','a'),status:'STARTED'});streamBlocks.set('reopen-old',{});
  await select('#session=a');const previousSession=structuredClone(sessions.get('a')),reopen=deferred('GET /api/sessions/a');
  const reopening=select('#session=a&execution=a-run');await reopen.requested;delays.delete('GET /api/sessions/a');
  executions.get('reopen-old').status='SUCCEEDED';sessions.get('a').active_execution_id='reopen-new';
  executions.set('reopen-new',{...info('reopen-new','a'),status:'STARTED'});streamBlocks.set('reopen-new',{});
  const reopeningController=streamBlocks.get('reopen-old').controller;
  reopeningController.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('reopen-old'))+'\n\n'));reopeningController.close();await until('new current owner during session reopen',()=>Boolean(streamBlocks.get('reopen-new').controller) && node('send').type==='button');
  assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');
  reopen({session:previousSession,timeline:timeline('a')});await reopening;
  assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');assert.equal(node('send').type,'button');
  assert.match(node('execution-meta').textContent,/a-run/);assert.doesNotMatch(node('execution-meta').textContent,/Loading/);

  await select('#execution=a-run');const recent=deferred('GET /api/executions');
  node('list-action').value='recent';node('filter-form').requestSubmit();await recent.requested;
  await select('#session=b');recent.reject(new Error('old recent scan failed'));await settle();assert.equal(node('notice').textContent,'');
  const creation=deferred('POST /api/sessions');node('new-session').click();const creating=node('new-form').requestSubmit();await creation.requested;
  node('new-dialog').close();await select('#session=a');creation.reject(new Error('dismissed creation failed'));await creating;assert.equal(node('notice').textContent,'');
  const priorCreation=deferred('POST /api/sessions');node('new-session').click();const priorSession=node('new-dialog').dataset.sessionId;
  const priorCreating=node('new-form').requestSubmit();await priorCreation.requested;assert.equal(node('create-session').disabled,true);
  node('new-dialog').close();node('new-session').click();assert.equal(node('create-session').disabled,false);
  const activeCreation=deferred('POST /api/sessions'),activeCreating=node('new-form').requestSubmit();await activeCreation.requested;assert.equal(node('create-session').disabled,true);
  priorCreation({session_id:priorSession});await priorCreating;assert.equal(node('create-session').disabled,true,'A prior creation cannot enable the pending dialog submit');
  activeCreation.reject(new Error('current creation failed'));await activeCreating;assert.equal(node('create-session').disabled,false);assert.match(node('notice').textContent,/current creation failed/);node('new-dialog').close();

  detailResponses.set('/api/executions/effect-run/recovery',{items:[{tool_name:'write',operation_id:'effect-operation',fence:1,tool_call_id:'call'}],next_cursor:null});
  for(const success of [false,true]){
    await select('#execution=effect-run');await detail('recovery',/Resume stopped execution/);
    const resolution=deferred('POST /api/executions/effect-run/resolve');
    const resolving=node('inspector-content').children.find(child=>child.className==='detail-card').children.find(child=>child.textContent==='not applied').click();await resolution.requested;
    await select('#session=b');await detail('history',/History marker/);
    const historyReads=()=>calls.filter(item=>item.key==='/api/executions/b-run/history').length,beforeResolution=historyReads();
    if(success)resolution({resolved:true});else resolution.reject(new Error('old resolution failed'));
    await resolving;assert.equal(node('notice').textContent,'');assert.equal(historyReads(),beforeResolution,'An old resolution cannot reload a newer panel');
  }
  sessions.get('a').active_execution_id=null;await select('#session=a');
  const recoverySelection=deferred('GET /api/executions/a-run'),openingRecovery=node('open-recovery').click();await recoverySelection.requested;
  await select('#session=b');await detail('history',/History marker/);const beforeLateRecovery=calls.length;
  recoverySelection(info('a-run'));await openingRecovery;
  assert.ok(!calls.slice(beforeLateRecovery).some(call=>call.key==='/api/executions/b-run/history'),'A stale recovery selection cannot reload the new SDK drilldown');
  assert.equal(node('detail-view').value,'history');
  console.log('Navigation contracts passed: stale responses, current owner during paging/reopen and independent repeated paging');process.exit(0);
}
if(process.argv[3]==='races'){
  await select('#execution=a-run');
  const oldRefresh=deferred('GET /api/executions/a-run');node('refresh').click();await oldRefresh.requested;
  const loading=deferred('GET /api/executions/b-run'),loadingSelection=select('#execution=b-run');await loading.requested;
  oldRefresh(info('a-run'));await settle();assert.doesNotMatch(node('notice').textContent,/null|execution_id/);
  loading(info('b-run'));await loadingSelection;assert.match(node('execution-meta').textContent,/b-run/);assert.equal(node('notice').textContent,'');
  const activate=async id=>{
    sessions.get('a').active_execution_id=id;executions.set(id,{...info(id,'a'),status:'STARTED'});streamBlocks.set(id,{});
    await select('#session=a');
    if(node('inspector').hidden)node('inspector-toggle').click();node('detail-turn').value='a-run';await node('detail-turn').onchange();
    return streamBlocks.get(id).controller;
  };
  const snapshot=(controller,id)=>{controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get(id))+'\n\n'));controller.close();};
  let controller=await activate('owner-one');
  node('filter-form').requestSubmit();await until('running sidebar before terminal',()=>node('list').textContent.includes('Running'));
  const staleInfo={...executions.get('owner-one')},late=deferred('GET /api/executions/owner-one');
  node('refresh').click();await late.requested;delays.delete('GET /api/executions/owner-one');
  const staleList=deferred('GET /api/sessions');node('filter-form').requestSubmit();await staleList.requested;
  const listReadsBefore=calls.filter(call=>call.key==='/api/sessions').length;
  node('list').children.find(item=>item.textContent.includes('Beta')).focus();
  executions.get('owner-one').status='CANCELLED';sessions.get('a').active_execution_id=null;snapshot(controller,'owner-one');await until('released session after terminal snapshot',()=>node('current-status').textContent==='Session available');
  assert.doesNotMatch(node('list').textContent,/Running/,'Canonical terminal release updates the sidebar without Refresh');
  assert.match(document.activeElement?.textContent || '',/Beta/,'Background completion preserves the focused sidebar row');
  assert.equal(calls.filter(call=>call.key==='/api/sessions').length,listReadsBefore,'Projecting accepted session metadata adds no list request');
  const rowsBefore=node('list').children;node('prompt').focus();
  staleList({items:[{...sessions.get('a'),active_execution_id:'owner-one'},sessions.get('b')],next_cursor:null});await until('stale list response rendered',()=>node('list').children!==rowsBefore);
  assert.doesNotMatch(node('list').children.find(item=>item.className.includes('active')).textContent,/Running/,'A late older list read cannot overwrite accepted session release');
  assert.equal(document.activeElement,node('prompt'),'Background list refresh does not steal composer focus');
  const newOwnerList=deferred('GET /api/sessions');node('filter-form').requestSubmit();await newOwnerList.requested;
  newOwnerList({items:[{...sessions.get('a'),active_execution_id:'external-run'},sessions.get('b')],next_cursor:null});await until('newer same-revision list owner visible',()=>node('list').textContent.includes('Running'));
  const renamedList=deferred('GET /api/sessions');node('filter-form').requestSubmit();await renamedList.requested;
  renamedList({items:[{...sessions.get('a'),revision:1,metadata:{title:'Renamed elsewhere'},active_execution_id:'external-run'},sessions.get('b')],next_cursor:null});await until('newer revision list title visible',()=>node('list').textContent.includes('Renamed elsewhere'));
  late(staleInfo);await settle();assert.equal(node('send').type,'submit');assert.equal(node('end-active').hidden,true);assert.equal(node('current-status').textContent,'Session available');

  // Snapshot delivery and response EOF are distinct; an older Refresh cannot undo terminal truth.
  controller=await activate('owner-held');node('show-active').click();await until('selected active owner details',()=>node('execution-meta').textContent.includes('owner-held') && !node('execution-meta').textContent.includes('Loading'));
  const started={...executions.get('owner-held')},refresh=deferred('GET /api/executions/owner-held');node('refresh').click();await refresh.requested;
  executions.get('owner-held').status='CANCELLED';controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('owner-held'))+'\n\n'));await until('terminal snapshot before EOF',()=>node('execution-meta').textContent.includes('CANCELLED'));
  refresh(started);await settle();assert.equal(node('send').type,'submit');assert.match(node('execution-meta').textContent,/CANCELLED/);assert.doesNotMatch(node('current-status').textContent,/STARTED/);
  sessions.get('a').active_execution_id=null;controller.close();await until('completed terminal readback',()=>node('connection').textContent==='Observation: Complete');

  controller=await activate('owner-two');
  executions.set('owner-three',{...info('owner-three','a'),status:'STARTED'});streamBlocks.set('owner-three',{});
  executions.get('owner-two').status='SUCCEEDED';sessions.get('a').active_execution_id='owner-three';controller.error(new Error('closed without snapshot'));await until('next owner observation',()=>Boolean(streamBlocks.get('owner-three').controller));
  controller=streamBlocks.get('owner-three').controller;assert.ok(controller);assert.equal(node('send').type,'button');assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');
  assert.equal(node('end-active').hidden,false);assert.equal(calls.filter(item=>item.method==='POST').length,0);
  for(const success of [false,true]){
    const end=deferred('POST /api/executions/owner-three/cancel'),ending=node('end-active').click();await end.requested;
    const detail=deferred('GET /api/executions/a-run/models');tab('models').click();await detail.requested;detail.reject(new Error('new detail error'));await until('new detail error',()=>node('notice').textContent.includes('new detail error'));
    const latest=node('notice').textContent;assert.match(latest,/new detail error/);
    if(success){executions.get('owner-three').status='CANCELLED';sessions.get('a').active_execution_id=null;end({execution_id:'owner-three',cancelled:true});}
    else end.reject(new Error('old End response lost'));
    await ending;assert.equal(node('notice').textContent,latest);tab('overview').click();
  }
  snapshot(controller,'owner-three');await until('completed next owner release',()=>node('current-status').textContent==='Session available');

  controller=await activate('owner-four');
  executions.get('owner-four').status='CANCELLED';networkFailures.add('GET /api/sessions/a');snapshot(controller,'owner-four');await until('failed terminal session readback',()=>node('connection').textContent.includes('read unavailable'));
  assert.match(node('connection').textContent,/read unavailable/);assert.equal(node('connection').hidden,false);
  networkFailures.clear();streamBlocks.delete('owner-four');executions.set('owner-five',{...info('owner-five','a'),status:'STARTED'});streamBlocks.set('owner-five',{});sessions.get('a').active_execution_id='owner-five';
  await until('observation after Runtime read recovery',()=>Boolean(streamBlocks.get('owner-five').controller));controller=streamBlocks.get('owner-five').controller;assert.ok(controller);assert.equal(node('send').getAttribute('aria-label'),'Stop current turn');
  // A finite nonterminal execution tail pauses within the same session stream.
  snapshot(controller,'owner-five');await until('explicit paused boundary',()=>node('connection').textContent.includes('Paused'));
  assert.equal(streamBlocks.get('owner-five').controller,controller);
  sessionSources.at(-1).disconnect();
  await until('native reconnect reattaches the active execution',()=>streamBlocks.get('owner-five').controller!==controller);
  controller=streamBlocks.get('owner-five').controller;
  executions.get('owner-five').status='RECOVERY_REQUIRED';snapshot(controller,'owner-five');await until('explicit recovery boundary',()=>node('connection').textContent.includes('Recovery required'));
  const watches=calls.filter(item=>item.key==='/api/executions/owner-five/events').length;await new Promise(resolve=>setTimeout(resolve,650));
  assert.equal(calls.filter(item=>item.key==='/api/executions/owner-five/events').length,watches);assert.match(node('connection').textContent,/Recovery required/);
  // Successful competing readbacks must not turn a final snapshot into a reconnect.
  const partialId='partial-cancel',partialText='Received partial content stays incomplete';
  const previousTurn=timeline('a').items[0];
  sessions.get('a').active_execution_id=partialId;
  executions.set(partialId,{...info(partialId,'a'),status:'STARTED'});
  timelineOverrides.set('a',{items:[previousTurn,{execution_id:partialId,status:'STARTED',created_at:'2026-01-02T00:00:00Z',user_input:'slow',conversation_committed:false,items:[]}],next_cursor:null});
  streamBlocks.set(partialId,{});await select('#session=a&execution=a-run');
  node('chat-mode').click();controller=streamBlocks.get(partialId).controller;
  const partialTurn=()=>descendants(node('conversation')).find(item=>item.dataset.execution===partialId);
  controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:partialId,depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:partialText}}}})+'\n\n'));
  controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:partialId,depth:0,event:{event_type:'ASSISTANT_THINKING_DELTA',payload:{text:'Partial thinking'}}}})+'\n\n'));
  await until('partial live text and thinking',()=>node('live').textContent.includes(partialText) && partialTurn().textContent.includes('Partial thinking'));assert.match(node('live').textContent,/Received partial content stays incomplete/);
  const beforeStop=calls.length;
  const stop=deferred(`POST /api/executions/${partialId}/cancel`);
  const stopping=node('send').click();await stop.requested;
  executions.get(partialId).status='CANCELLED';sessions.get('a').active_execution_id=null;
  timelineOverrides.get('a').items[1].status='CANCELLED';
  const finishFinalRead=deferred('GET /api/sessions/a');
  snapshot(controller,partialId);await finishFinalRead.requested;delays.delete('GET /api/sessions/a');
  stop({execution_id:partialId,cancelled:true});await stopping;
  finishFinalRead({session:sessions.get('a'),timeline:timeline('a')});await until('terminal observation after competing Stop readback',()=>node('connection').textContent==='Observation: Complete');
  assert.match(node('live').textContent,/Received partial content stays incomplete/);
  assert.match(partialTurn().textContent,/Partial thinking/);
  assert.match(node('live').textContent,/incomplete/);
  assert.equal(node('current-status').textContent,'Session available');
  assert.match(node('notice').textContent,/Cancellation confirmed.*Session released/);
  assert.equal(calls.filter(item=>item.key===`/api/executions/${partialId}/events`).length,0);
  const stopCalls=calls.slice(beforeStop);
  assert.equal(stopCalls.filter(call=>call.method==='GET' &&
    call.key===`/api/executions/${partialId}`).length,0,'the authorized cancellation snapshot replaces the execution readback');
  const stopHistory=stopCalls.filter(call=>call.method==='GET' && call.key==='/api/sessions/a');
  assert.equal(stopHistory.length,1,'Stop and the terminal stream share one canonical History read');
  assert.equal(stopHistory[0].query.execution_id,partialId,'read the stopped turn, not a page of previous turns');
  assert.equal(stopHistory[0].query.turn_state,undefined);
  assert.equal(stopCalls.filter(call=>call.method==='GET' && call.key==='/api/executions/a-run').length,0,
    'Stop does not refresh an unrelated selected turn');
  const lateId='stop-response-after-terminal';
  controller=await activate(lateId);
  const lateStop=deferred(`POST /api/executions/${lateId}/cancel`);
  const lateStopping=node('send').click();await lateStop.requested;
  executions.get(lateId).status='CANCELLED';sessions.get('a').active_execution_id=null;
  snapshot(controller,lateId);
  await until('Stop reconciles before its mutation response',()=>node('notice').textContent.includes('Session released'));
  await until('terminal observation finishes',()=>node('connection').textContent==='Observation: Complete');
  const settledNotice=node('notice').textContent,settledReads=calls.length;
  lateStop({execution_id:lateId,cancelled:true});await lateStopping;
  assert.equal(node('notice').textContent,settledNotice,'late mutation response cannot replace confirmed cancellation');
  assert.equal(calls.length,settledReads,'late mutation response does not read state again');
  const noTailId='stop-without-execution-tail';
  const noTailTurn={...previousTurn,execution_id:noTailId,status:'STARTED',user_input:'Stop with missing tail',conversation_committed:false,items:[]};
  timelineOverrides.set('a',{items:[previousTurn,noTailTurn],next_cursor:null});
  await activate(noTailId);
  const beforeNoTailStop=calls.length,noTailStop=deferred(`POST /api/executions/${noTailId}/cancel`);
  const noTailStopping=node('send').click();await noTailStop.requested;
  const cancelled={...noTailTurn,status:'CANCELLED',conversation_committed:true,error_code:'EXECUTION_CANCELLED'};
  timelineOverrides.set('a',{items:[previousTurn,cancelled],next_cursor:null});
  executions.get(noTailId).status='CANCELLED';sessions.get('a').active_execution_id=null;
  await until('release and exact History confirm Stop even without an execution snapshot',()=>node('notice').textContent.includes('Session released'));
  noTailStop({execution_id:noTailId,cancelled:true});await noTailStopping;
  const noTailCalls=calls.slice(beforeNoTailStop);
  assert.equal(noTailCalls.filter(call=>call.key===`/api/executions/${noTailId}`).length,0);
  assert.deepEqual(noTailCalls.filter(call=>call.key==='/api/sessions/a').map(call=>call.query.execution_id),[noTailId]);
  const oldId='old-commit-in-flight',newId='next-turn';
  const oldTurn={execution_id:oldId,status:'STARTED',created_at:'2026-01-02T00:00:00Z',
    user_input:'Old in-flight question',conversation_committed:false,items:[]};
  const oldDone={...oldTurn,status:'CANCELLED',conversation_committed:true,error_code:'EXECUTION_CANCELLED'};
  timelineOverrides.set('a',{items:[previousTurn,oldTurn],next_cursor:'older-page'});
  controller=await activate(oldId);
  executions.get(oldId).status='CANCELLED';sessions.get('a').active_execution_id=null;
  const oldHistory=deferred('GET /api/sessions/a');
  snapshot(controller,oldId);await oldHistory.requested;delays.delete('GET /api/sessions/a');
  await until('composer can send while older History is pending',()=>!node('send').disabled);
  const nextAdmission=deferred('POST /api/sessions/a/messages');
  node('prompt').value='Follow-up';const nextSending=node('composer').requestSubmit();
  await nextAdmission.requested;
  timelineOverrides.set('a',{items:[previousTurn,oldDone,{...oldTurn,execution_id:newId,user_input:'Follow-up'}],next_cursor:'older-page'});
  executions.set(newId,{...info(newId,'a'),status:'STARTED'});streamBlocks.set(newId,{});sessions.get('a').active_execution_id=newId;
  nextAdmission({execution_id:newId});await nextSending;
  assert.equal(canSend(),false,'newly admitted turn holds the composer');
  oldHistory({session:{...sessions.get('a'),active_execution_id:null},timeline:{items:[oldDone],next_cursor:null}});
  await until('previous committed turn updates in place after the successor',()=>node('conversation').textContent.includes('Execution cancelled.'));
  assert.equal(canSend(),false,'older exact History cannot clear the new owner');
  assert.equal(node('turns-more').hidden,false,'incremental exact History preserves the earlier page cursor');
  const thirdId='directly-observed-successor',beforeDirect=calls.length;
  const nextDone={...oldTurn,execution_id:newId,status:'SUCCEEDED',user_input:'Follow-up',conversation_committed:true,
    items:[{item_kind:'assistant',content:'Follow-up finish'}]};
  timelineOverrides.set('a',{items:[previousTurn,oldDone,nextDone,{...oldTurn,execution_id:thirdId,user_input:'Another tab'}],
    next_cursor:'older-page'});
  executions.set(newId,info(newId,'a'));executions.set(thirdId,{...info(thirdId,'a'),status:'STARTED'});streamBlocks.set(thirdId,{});
  sessions.get('a').active_execution_id=thirdId; // New owner arrives before the preceding execution tail.
  await until('direct replacement reads both specific turns',()=>node('conversation').textContent.includes('Follow-up finish')
    && node('conversation').textContent.includes('Another tab'));
  const directHistory=calls.slice(beforeDirect).filter(call=>call.method==='GET' && call.key==='/api/sessions/a');
  assert.deepEqual(directHistory.map(call=>[call.query.execution_id,call.query.turn_state]),[[newId,undefined],[thirdId,'active']]);
  assert.equal(canSend(),false);
  assert.equal(node('turns-more').hidden,false);
  console.log('Observation and End notice race contracts passed');process.exit(0);
}

if(process.argv[3]==='workspace'){
  const descendants=node=>[node,...node.children.flatMap(child=>child.children?descendants(child):[])];
  const markdown='## Question\n\n- **bold**\n\n```js\nconst x = "<tag>";\n```';
  const old=timeline('a').items[0];
  timelineOverrides.set('a',{items:[{...old,user_input:{version:1,prompt:{kind:'text',text:markdown},files:[{path:'src/example.py',size:12,media_type:'text/plain'}],attachments:[]},items:[{item_kind:'assistant',content:'| A | B |\n| --- | --- |\n| 1 | 2 |'}]}],next_cursor:null});
  await select('#session=a');
  const rendered=descendants(node('conversation')).filter(item=>item.className==='markdown').map(item=>item.innerHTML).join('');
  assert.match(rendered,/<h2>Question/);assert.match(rendered,/<table>/);
  assert.match(node('conversation').textContent,/src\/example.py/);
  assert.doesNotMatch(node('conversation').textContent,/Original input|Markdown source/);
  assert.equal(descendants(node('conversation')).some(item=>item.className==='message-source'),false);
  assert.ok(!descendants(node('conversation')).some(item=>item.tagName==='BUTTON' && item.textContent==='Copy'));
  assert.doesNotMatch(rendered,/<button\b/,'Markdown code renders without Copy controls');
  node('prompt').value='Unsent **Alpha**';node('planning').checked=true;
  await select('#session=b');assert.equal(node('prompt').value,'');node('prompt').value='Beta draft';
  await select('#session=a');
  assert.equal(node('prompt').value,'Unsent **Alpha**');assert.equal(node('planning').checked,true);
  const rejected=deferred('POST /api/sessions/a/messages'),rejectedSend=node('composer').requestSubmit();await rejected.requested;
  rejected({code:'SESSION_BUSY'},409);await rejectedSend;
  assert.equal(node('prompt').value,'Unsent **Alpha**');
  const sends=calls.filter(item=>item.key==='/api/sessions/a/messages').length;
  sessions.get('a').active_execution_id='a-live';executions.set('a-live',{...info('a-live','a'),status:'STARTED'});
  timelineOverrides.set('a',{items:[old,{...old,execution_id:'a-live',status:'STARTED',conversation_committed:false,user_input:'Current question',items:[]}],next_cursor:null});
  streamBlocks.set('a-live',{});await select('#session=a');
  const observations=()=>calls.filter(item=>item.key==='/api/executions/a-live/events');
  if(node('inspector').hidden)node('inspector-toggle').click();node('detail-turn').value='a-run';await node('detail-turn').onchange();
  assert.match(node('execution-meta').textContent,/a-run/);assert.equal(node('send').type,'button');assert.equal(node('end-active').hidden,false);
  let controller=streamBlocks.get('a-live').controller;
  const delta=(value,cursor='cursor-one')=>controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',cursor,item:{execution_id:'a-live',agent_id:'default',depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:value}}}})+'\n\n'));
  delta('**Live');await until('initial live response',()=>node('live').textContent.includes('Live'));assert.match(node('live').textContent,/Live/);
  const observed=observations().length;
  view('metrics').click();await hashChanged;assert.equal(node('metrics-view').hidden,false);
  delta(' response**');await until('background live response',()=>node('live').textContent.includes('Live response'));view('sessions').click();await hashChanged;
  assert.equal(node('metrics-view').hidden,true);assert.equal(observations().length,observed);
  assert.match(node('live').textContent,/Live response/);assert.match(node('execution-meta').textContent,/a-run/);
  assert.equal(node('prompt').value,'Unsent **Alpha**');assert.equal(calls.filter(item=>item.key==='/api/sessions/a/messages').length,sends);
  assert.ok(descendants(node('live')).some(item=>item.className==='markdown' && item.innerHTML.includes('<strong>Live response</strong>')));
  // A network interruption reconnects the same EventSource without polling state.
  const source=sessionSources.at(-1),beforeReconnect=calls.length;
  controller.error(new Error('transport interrupted'));
  await until('reattached interrupted stream',()=>streamBlocks.get('a-live').controller!==controller);
  controller=streamBlocks.get('a-live').controller;assert.ok(controller);
  assert.equal(sessionSources.at(-1),source);
  assert.equal(streamBlocks.get('a-live').resumeCursor,'cursor-one');
  assert.equal(calls.length,beforeReconnect);
  delta('Reattached **response**');await until('reattached live response',()=>node('live').textContent.includes('Reattached response'));assert.match(node('live').textContent,/Reattached response/);assert.match(node('live').textContent,/Live response/);
  assert.equal(calls.filter(item=>item.method==='POST' && item.key.endsWith('/recover')).length,0);
  // Owner actions stay on the current turn while the inspector shows an old one.
  const stop=deferred('POST /api/executions/a-live/cancel'),stopping=node('send').click();node('send').click();await stop.requested;
  assert.equal(calls.filter(item=>item.key==='/api/executions/a-live/cancel').length,1);
  executions.get('a-live').status='CANCELLING';stop({execution_id:'a-live',cancelled:false});await stopping;
  assert.match(node('execution-meta').textContent,/a-run/);assert.match(node('notice').textContent,/terminal outcome is not yet confirmed/);
  globalThis.confirm=()=>false;await node('end-active').click();assert.equal(calls.filter(item=>item.key==='/api/executions/a-live/recover').length,0);
  globalThis.confirm=()=>true;const recover=deferred('POST /api/executions/a-live/recover'),recovering=node('end-active').click();await recover.requested;
  executions.get('a-live').status='CANCELLED';sessions.get('a').active_execution_id=null;recover({execution_id:'a-live'});await recovering;
  assert.match(node('notice').textContent,/ended and session released/);assert.match(node('execution-meta').textContent,/a-run/);
  controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('a-live'))+'\n\n'));controller.close();streamBlocks.delete('a-live');await until('completed stopped live stream releases session',()=>node('current-status').textContent==='Session available');
  view('executions').click();await hashChanged;assert.equal(node('conversation-column').hidden,true);assert.equal(node('execution-list').hidden,false);assert.equal(node('browse-panel').parentElement,node('execution-list'));assert.equal(node('execution-live').textContent,'');
  assert.equal(node('composer').hidden,true);view('sessions').click();await hashChanged;assert.equal(node('browse-panel').parentElement,node('sidebar-browse'));assert.equal(node('prompt').value,'Unsent **Alpha**');
  // Successful admission while another page is open must not resurrect its prompt.
  node('prompt').value='Accepted while browsing';const admitted=deferred('POST /api/sessions/a/messages');
  const admission=node('composer').requestSubmit();await admitted.requested;view('metrics').click();await hashChanged;
  admitted({execution_id:'a-run'});await admission;view('sessions').click();await hashChanged;assert.equal(node('prompt').value,'');
  node('prompt').value='Accepted before next edit';const nextAdmission=deferred('POST /api/sessions/a/messages');
  const nextSend=node('composer').requestSubmit();await nextAdmission.requested;view('executions').click();await hashChanged;node('prompt').value='Newer draft';
  nextAdmission({execution_id:'a-run'});await nextSend;view('sessions').click();await hashChanged;assert.equal(node('prompt').value,'Newer draft');
  console.log('Workspace contracts passed: Markdown without Copy, drafts, inspection, Metrics, reattachment and active-owner controls');process.exit(0);
}

sessions.get('a').active_execution_id='active-other';executions.set('active-other',{...info('active-other','a'),status:'STARTED'});
await select('#session=a&execution=a-run');
assert.match(node('current-status').textContent,/Session occupied/);assert.equal(node('show-active').hidden,false);
assert.doesNotMatch(node('current-status').textContent,/SUCCEEDED/);
node('show-active').click();await until('active execution details',()=>node('execution-meta').textContent.includes('active-other') && !node('execution-meta').textContent.includes('Loading'));assert.match(node('current-status').textContent,/Session occupied · STARTED/);
assert.equal(node('inspector').hidden,false);assert.equal(node('send').type,'button');
node('inspector-close').click();assert.equal(node('send').type,'button');
sessions.get('a').active_execution_id=null;await select('#session=a');

// A session response cannot overwrite a newer navigation.
const releaseA=deferred('GET /api/sessions/a');
const oldSelection=select('#session=a');await releaseA.requested;await select('#session=b');
releaseA({session:sessions.get('a'),timeline:timeline('a')});await oldSelection;
assert.equal(node('conversation-title').textContent,'Beta');

// Changing inspector tabs invalidates the previous request.
const releaseModels=deferred('GET /api/executions/b-run/models');
tab('models').click();await releaseModels.requested;await detail('history',/History marker/);
releaseModels({items:[{model_request_seq:999,status:'SUCCEEDED',model:{},execution_id:'b-run'}],next_cursor:null});await settle();
assert.match(node('inspector-content').textContent,/History marker/);
assert.doesNotMatch(node('inspector-content').textContent,/999/);

// A child trace read cannot apply its selectors after the user changes selection.
detailResponses.set('/api/executions/b-run/trace',{items:[{execution_id:'trace-child',step_event_seq:1,payload:{agent_run_seq:7,model_request_seq:9}}],next_cursor:null});
await detail('trace',/Read SDK content/);
const readChild=node('inspector-content').children[0].children[1].children.find(child=>child.tagName==='BUTTON' && child.textContent==='Read SDK content');
const releaseTraceChild=deferred('GET /api/executions/trace-child');
const childRead=readChild.click();await releaseTraceChild.requested;await select('#session=a');await detail('models',/No records|No durable detail/);
const afterTraceNavigation=calls.length;
releaseTraceChild(info('trace-child','b'));await childRead;
assert.equal(location.hash,'#session=a');
assert.equal(node('detail-view').value,'models');
assert.ok(!calls.slice(afterTraceNavigation).some(call=>call.key==='/api/executions/a-run/history'));
detailResponses.delete('/api/executions/b-run/trace');

for(const destination of ['tab','execution','current']){
  await select('#session=b');
  detailResponses.set('/api/executions/b-run/trace',{items:[{execution_id:'trace-child',step_event_seq:1,payload:{agent_run_seq:7,model_request_seq:9}}],next_cursor:null});
  await detail('trace',/Read SDK content/);
  const read=node('inspector-content').children[0].children[1].children.find(child=>child.tagName==='BUTTON' && child.textContent==='Read SDK content');
  const release=deferred('GET /api/executions/trace-child'),childRead=read.click();await release.requested;
  if(destination==='tab')await detail('models',/No records|No durable detail/);
  if(destination==='execution')await select('#session=b&execution=b-run');
  const beforeReadback=calls.length;release(info('trace-child','b'));await childRead;
  const content=calls.slice(beforeReadback).filter(call=>call.key.endsWith('/history'));
  if(destination==='current'){
    assert.equal(content.length,1);assert.equal(content[0].key,'/api/executions/trace-child/history');
    assert.equal(content[0].query.agent_run_seq,'7');assert.equal(content[0].query.model_request_seq,'9');
  }else{
    assert.equal(content.length,0,destination);
    if(destination==='tab')assert.equal(node('detail-view').value,'models');
    else assert.match(node('execution-meta').textContent,/b-run/);
  }
  detailResponses.delete('/api/executions/b-run/trace');
}

// A pending execution action cannot navigate away from a newer selection.
await select('#session=a');
const releaseRetry=deferred('POST /api/executions/a-run/retry');
const retry=node('retry').click();await releaseRetry.requested;await select('#session=b');
releaseRetry({execution_id:'a-retried'});await retry;
assert.equal(location.hash,'#session=b');
assert.equal(node('conversation-title').textContent,'Beta');

// While metadata for a newly selected execution is loading, old controls are disabled.
const releaseExecution=deferred('GET /api/executions/a-run'),executionSelection=select('#session=a');
await releaseExecution.requested;
assert.equal(node('retry').disabled,true);
releaseExecution(info('a-run'));await executionSelection;assert.equal(node('retry').disabled,false);

// An uncertain fork preserves both destination identity and idempotency key.
await node('fork-session').click();await hashChanged;
await node('fork-session').click();await hashChanged;
const forks=calls.filter(call=>call.key==='/api/sessions/a/fork');
assert.equal(forks.length,2);
assert.equal(forks[0].body.new_session_id,forks[1].body.new_session_id);
assert.equal(forks[0].body.request_id,forks[1].body.request_id);

// Dismissing an in-flight creation cannot close or navigate a newer dialog.
const releaseCreate=deferred('POST /api/sessions');
node('new-session').click();node('new-title').value='<img src=x onerror=alert(1)>';
const create=node('new-form').requestSubmit();await releaseCreate.requested;
const oldSession=node('new-dialog').dataset.sessionId;
node('new-dialog').close();node('new-session').click();const newerSession=node('new-dialog').dataset.sessionId;
const priorHash=location.hash;releaseCreate({session_id:oldSession});await create;
assert.equal(node('new-dialog').open,true);assert.equal(node('new-dialog').dataset.sessionId,newerSession);assert.equal(location.hash,priorHash);
node('new-dialog').close();

// Repeated submit during one in-flight request invokes start only once.
await select('#session=a');
const beforeSend=calls.length;
const releaseSend=deferred('POST /api/sessions/a/messages');node('prompt').value='Repeated message';
const send=node('composer').requestSubmit();node('composer').requestSubmit();await releaseSend.requested;
assert.equal(calls.filter(call=>call.key==='/api/sessions/a/messages').length,1);
node('prompt').value='Next draft';releaseSend({execution_id:'a-run'});await send;assert.equal(node('prompt').value,'Next draft');
const sendHistory=calls.slice(beforeSend).filter(call=>call.method==='GET' && call.key==='/api/sessions/a');
assert.equal(sendHistory.length,1);
assert.equal(sendHistory[0].query.execution_id,'a-run');
assert.equal(sendHistory[0].query.turn_state,'active');
assert.equal(node('inspector').hidden,true,'Send must preserve the conversation-only view');
for(const open of [false,true]){
  if(node('inspector').hidden===open)node('inspector-toggle').click();
  const renamed=deferred('POST /api/sessions/a/update'),rename=node('rename-session').click();await renamed.requested;renamed({session_id:'a'});await rename;
  assert.equal(node('inspector').hidden,!open,'Rename must preserve the panel choice');
}
node('inspector-close').click();

// Known admission rejection gets a new key only on the next explicit send.
for(const code of ['SESSION_BUSY','SESSION_CONFLICT']) {
  node('prompt').value=`Rejected ${code}`;
  const rejected=deferred('POST /api/sessions/a/messages'),send=node('composer').requestSubmit();
  await rejected.requested;
  rejected({code,operation_id:'web',safe_details:{reason:'<script>safe detail</script>'},exception_message:'private diagnostic'},409);await send;
  const first=calls.filter(call=>call.key==='/api/sessions/a/messages').at(-1);
  assert.equal(node('prompt').value,`Rejected ${code}`);
  assert.match(node('notice').textContent,/this message was not started/);
  assert.match(node('notice').textContent,/POST \/api\/session\/messages/);
  assert.match(node('notice').textContent,/<script>safe detail<\/script>/);
  assert.doesNotMatch(node('notice').textContent,/private diagnostic/);
  assert.equal(calls.filter(call=>call.key==='/api/sessions/a/messages').at(-1),first);
  const retried=deferred('POST /api/sessions/a/messages'),retry=node('composer').requestSubmit();
  await retried.requested;
  const next=calls.filter(call=>call.key==='/api/sessions/a/messages').at(-1);
  assert.notEqual(next.body.request_id,first.body.request_id);
  assert.equal(next.body.prompt,first.body.prompt);
  retried({execution_id:'a-run'});await retry;
}

// Unknown commit and network outcomes preserve the identity of the original send.
for(const failure of ['STORAGE_COMMIT_UNKNOWN','network']) {
  node('prompt').value=`Uncertain ${failure}`;
  const uncertain=deferred('POST /api/sessions/a/messages'),send=node('composer').requestSubmit();
  await uncertain.requested;
  const first=calls.filter(call=>call.key==='/api/sessions/a/messages').at(-1);
  if(failure==='network')uncertain.reject(new TypeError('Network unavailable'));
  else uncertain({code:failure},503);
  await send;
  const repeated=deferred('POST /api/sessions/a/messages'),retry=node('composer').requestSubmit();
  await repeated.requested;
  assert.equal(calls.filter(call=>call.key==='/api/sessions/a/messages').at(-1).body.request_id,first.body.request_id);
  repeated({execution_id:'a-run'});await retry;
}

// A rejected send cannot place its error in a newer conversation.
node('prompt').value='Old selection draft';
const oldSend=deferred('POST /api/sessions/a/messages');
const oldSubmission=node('composer').requestSubmit();await oldSend.requested;await select('#session=b');
oldSend({code:'SESSION_BUSY'},409);await oldSubmission;
assert.equal(node('conversation-title').textContent,'Beta');assert.equal(node('notice').textContent,'');
await select('#session=a');

// Refreshing an old turn must not clear a new live turn selected in the same session.
executions.set('a-new',{...info('a-new'),status:'RUNNING'});
const older=timeline('a').items[0];
streamBlocks.set('a-new',{});sessions.get('a').active_execution_id='a-new';
timelineOverrides.set('a',{items:[older,{...older,execution_id:'a-new',user_input:'new question',conversation_committed:false,items:[]}],next_cursor:null});
await select('#session=a&execution=a-run');
const releaseRefresh=deferred('GET /api/sessions/a');node('refresh').click();await releaseRefresh.requested;
const newTurn=node('conversation').children.find(child=>child.textContent.includes('new question'));
if(node('inspector').hidden)node('inspector-toggle').click();node('detail-turn').value='a-new';await node('detail-turn').onchange();await until('live stream opened',()=>Boolean(streamBlocks.get('a-new').controller));
const stream=streamBlocks.get('a-new');
stream.controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:'a-new',agent_id:'default',depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:'New execution text'}}},cursor:'resume-cursor'})+'\n\n'));
await until('live assistant text',()=>node('live').textContent.includes('New execution text'));assert.match(node('live').textContent,/New execution text/);
const liveEvent=(event_type,seq,depth=0,payload={})=>stream.controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:depth?'child':'a-new',agent_id:'default',depth,event:{event_type,durable_seq:seq,payload}},cursor:null})+'\n\n'));
liveEvent('TOOL_CALL_STARTED',1);liveEvent('MODEL_REQUEST_STARTED',2);
await settle();assert.equal(node('live-activity'),undefined);
assert.doesNotMatch(newTurn.textContent,/Incomplete turn; history is not yet committed/);
liveEvent('EXECUTION_FAILED',3,1);
liveEvent('MODEL_REQUEST_FINISHED',4,0,{agent_run_seq:1,model_request_seq:1,status:'FAILED'});
liveEvent('TOOL_CALL_FINISHED',5,0,{agent_run_seq:1,call_id:'failed-call',tool_name:'query',status:'FAILED',error_code:'TOOL_RETRY_REQUIRED'});
liveEvent('MODEL_REQUEST_FINISHED',6,0,{agent_run_seq:1,model_request_seq:2,status:'CANCELLED'});
liveEvent('TOOL_CALL_FINISHED',7,0,{agent_run_seq:1,call_id:'successful-call',tool_name:'query',status:'SUCCEEDED'});
for(const [index,event] of ['EXECUTION_START_UNKNOWN','EXECUTION_RECOVERY_REQUIRED','CANCEL_REQUESTED','EXECUTION_CANCELLED'].entries())liveEvent(event,8+index);
await until('final event in stream batch',()=>node('live').textContent.includes('execution cancelled'));
for(const name of ['execution failed','model request finished · FAILED','tool call finished · FAILED · TOOL_RETRY_REQUIRED','model request finished · CANCELLED','execution start unknown','execution recovery required','cancel requested','execution cancelled'])assert.ok(node('live').children.some(child=>child.className.includes('live-event') && child.textContent.includes(name)),name);
assert.equal(node('live-activity'),undefined);
assert.ok(!node('live').children.some(child=>child.className.includes('live-event') && child.textContent.includes('SUCCEEDED')));
const focusedChild=node('live').children.find(child=>child.className.includes('live-event') && child.textContent.includes('execution failed')).children.find(child=>child.tagName==='BUTTON');focusedChild.focus();liveEvent('TOOL_CALL_STARTED',12,0,{agent_run_seq:1,call_id:'next-call'});await settle();assert.equal(node('live-activity'),undefined);assert.equal(document.activeElement.dataset.liveFocus,focusedChild.dataset.liveFocus);
releaseRefresh({session:sessions.get('a'),timeline:timeline('a')});await settle();
assert.match(node('live').textContent,/New execution text/);assert.equal(node('live-activity'),undefined);
const focusBeforeRefresh=document.activeElement.dataset.liveFocus;
await refresh();assert.equal(node('live-activity'),undefined);
assert.equal(document.activeElement.dataset.liveFocus,focusBeforeRefresh);
// A disconnected running observation reconnects from the last Runtime cursor.
const disconnected=stream.controller;
disconnected.close();
await until('reconnected live stream',()=>stream.controller!==disconnected);
assert.equal(stream.resumeCursor,'resume-cursor');
assert.equal(calls.filter(call=>call.key==='/api/executions/a-new/events').length,0);
stream.controller.enqueue(new TextEncoder().encode('data: '+JSON.stringify({type:'event',item:{execution_id:'a-new',agent_id:'default',depth:0,event:{event_type:'ASSISTANT_TEXT_DELTA',payload:{text:'Reconnected execution text'}}},cursor:'next-cursor'})+'\n\n'));
await until('reconnected assistant text',()=>node('live').textContent.includes('Reconnected execution text'));
assert.match(node('live').textContent,/New execution text/);
timelineOverrides.delete('a');executions.set('a-new',info('a-new'));sessions.get('a').active_execution_id=null;
stream.controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('a-new'))+'\n\n'));
stream.controller.close();streamBlocks.delete('a-new');
await until('terminal stream canonical readback',()=>node('connection').textContent==='Observation: Complete');

// A late session read cannot re-open the conversation pane over Metrics.
const releaseAgain=deferred('GET /api/sessions/a'),oldMetricsSelection=select('#session=a');await releaseAgain.requested;const metricRows=node('metric-results').children;view('metrics').click();await until('metric results',()=>node('metric-results').children!==metricRows);
releaseAgain({session:sessions.get('a'),timeline:timeline('a')});await oldMetricsSelection;
assert.equal(node('metrics-view').hidden,false);assert.equal(node('conversation-view').hidden,true);
assert.equal(node('metric-name').tagName,'INPUT');
executions.set('orphan',{...info('orphan',null),status:'RECOVERY_REQUIRED'});await select('#execution=orphan');
assert.equal(node('composer').hidden,true);assert.equal(node('inspector').hidden,false);assert.equal(document.activeElement,node('execution-meta'));assert.equal(node('inspector-close').hidden,true);assert.equal(node('stop-run').hidden,false);assert.ok(node('execution-live'));

// Status alone never initiates cleanup; one stopped-executor confirmation gates it.
const recoveries=()=>calls.filter(call=>call.key==='/api/executions/orphan/recover');
const cancellations=()=>calls.filter(call=>call.key==='/api/executions/orphan/cancel');
await detail('recovery',/Resume stopped execution/);
for(const status of ['START_UNKNOWN','WAITING_DEFERRED','WAITING_RETRY','FINALIZING','SUCCEEDED']){
  executions.set('orphan',{...info('orphan',null),status});await refresh();
  assert.equal(node('resume-run').disabled,true,status);
}
for(const status of ['PENDING_START','STARTED','CANCELLING','RECOVERY_REQUIRED']){
  executions.set('orphan',{...info('orphan',null),status});await refresh();
  assert.equal(node('end-stopped').disabled,false);
  assert.equal(node('resume-run').disabled,false,status);
  assert.equal(recoveries().length,0);assert.equal(cancellations().length,0);
}
let recoveryConfirmation='';
globalThis.confirm=message=>{recoveryConfirmation=message;return false;};
await node('end-stopped').click();
assert.match(recoveryConfirmation,/previous executor has stopped/);assert.equal(recoveries().length,0);assert.equal(cancellations().length,0);
globalThis.confirm=()=>true;
const resetEnd=async(mode={},status='STARTED')=>{
  endMode=mode;sessions.get('a').active_execution_id='orphan';
  executions.set('orphan',{...info('orphan','a'),status});await select('#execution=orphan');
  await until('stopped execution status',()=>node('execution-meta').textContent.includes(status));
};
await resetEnd();
const releaseEndCancel=deferred('POST /api/executions/orphan/cancel');
const end=node('end-stopped').click();node('end-stopped').click();await releaseEndCancel.requested;
assert.equal(cancellations().length,1);assert.equal(node('end-stopped').disabled,true);
for(const id of ['stop-run','retry','fork-run'])assert.equal(node(id).disabled,true);
executions.get('orphan').status='CANCELLING';releaseEndCancel({execution_id:'orphan',cancelled:false});await end;
assert.equal(recoveries().length,1);assert.equal(executions.get('orphan').status,'CANCELLED');
assert.equal(sessions.get('a').active_execution_id,null);assert.match(node('notice').textContent,/ended and session released/);
assert.equal(calls.filter(call=>call.key==='/api/sessions/a' && call.query.include_timeline==='false').length>0,true);

// Unknown cancellation stays on the same key; a committed cancellation skips resend.
for(const commitCancel of [false,true]){
  await resetEnd({cancelError:'network outcome unknown',commitCancel});
  const start=cancellations().length,recoverStart=recoveries().length;
  await node('end-stopped').click();
  assert.equal(recoveries().length,recoverStart);assert.match(node('notice').textContent,/network outcome unknown/);
  await node('end-stopped').click();
  const sent=cancellations().slice(start);assert.equal(sent.length,commitCancel?1:2);
  if(!commitCancel)assert.equal(sent[0].body.request_id,sent[1].body.request_id);
  assert.match(node('notice').textContent,/ended and session released/);
}
await resetEnd({keepRecovery:true},'RECOVERY_REQUIRED');const beforeRecoveryRequired=recoveries().length;
assert.equal(node('end-stopped').hidden,false);assert.match(node('end-stopped').textContent,/free session/);
await node('end-stopped').click();
assert.equal(recoveries().length,beforeRecoveryRequired+1);assert.match(node('notice').textContent,/ended and session released/);

// Interruption after durable cancel is safe: a fresh attempt reads CANCELLING first.
await resetEnd({},'CANCELLING');const beforeResumeCancel=cancellations().length;
await node('end-stopped').click();assert.equal(cancellations().length,beforeResumeCancel);
assert.match(node('notice').textContent,/ended and session released/);

await resetEnd({recoverError:'recovery reply lost'});const beforeUnknownRecovery=recoveries().length;
await node('end-stopped').click();assert.equal(recoveries().length,beforeUnknownRecovery+1);
assert.match(node('notice').textContent,/recovery reply lost/);
// If that request completed, the next explicit attempt must not recover again.
executions.get('orphan').status='CANCELLED';sessions.get('a').active_execution_id=null;
await refresh();assert.equal(node('end-stopped').disabled,false);
await node('end-stopped').click();assert.equal(recoveries().length,beforeUnknownRecovery+1);
assert.match(node('notice').textContent,/ended and session released/);

// Uncertain recovery keeps its key, while Resume and End use separate operations.
await resetEnd({recoverError:'unknown end response'});
await node('end-stopped').click();const uncertainEnd=recoveries().at(-1);
await node('end-stopped').click();
assert.equal(recoveries().at(-1).body.request_id,uncertainEnd.body.request_id);
assert.match(node('notice').textContent,/ended and session released/);

await resetEnd({recoverError:'unknown end response'});await detail('recovery',/Resume stopped execution/);
await node('end-stopped').click();const endBeforeResume=recoveries().at(-1);
await node('resume-run').click();
assert.notEqual(recoveries().at(-1).body.request_id,endBeforeResume.body.request_id);

await resetEnd();await detail('recovery',/Resume stopped execution/);
const failedResume=deferred('POST /api/executions/orphan/recover');
const failedResuming=node('resume-run').click();await failedResume.requested;const resumeBeforeEnd=recoveries().at(-1);
failedResume.reject(new Error('unknown resume response'));await failedResuming;
await node('end-stopped').click();
assert.notEqual(recoveries().at(-1).body.request_id,resumeBeforeEnd.body.request_id);
assert.match(node('notice').textContent,/ended and session released/);

for(const [mode,status,message] of [
  [{blockCancel:true},'RECOVERY_REQUIRED',/STORAGE_CONFLICT/],
  [{keepCancelling:true},'STARTED',/still CANCELLING/],
  [{keepOwner:true},'STARTED',/session release is not confirmed/],
  [{effectError:true},'STARTED',/TOOL_EFFECT_OUTCOME_UNKNOWN/],
]){
  await resetEnd(mode,status);const before=recoveries().length;
  await node('end-stopped').click();assert.match(node('notice').textContent,message);
  assert.doesNotMatch(node('notice').textContent,/ended and session released/);
  if(mode.blockCancel)assert.equal(recoveries().length,before);
}
await resetEnd({directTerminal:true},'PENDING_START');const beforeDirect=recoveries().length;
await node('end-stopped').click();assert.equal(recoveries().length,beforeDirect);
assert.match(node('notice').textContent,/ended and session released/);
await resetEnd({nextOwner:'a-new'});await node('end-stopped').click();
assert.match(node('notice').textContent,/another execution now owns/);

// Failed owner readback remains retryable after a terminal refresh, without controls.
await resetEnd();const failedOwnerRead=deferred('GET /api/sessions/a');
const failedEnd=node('end-stopped').click();await failedOwnerRead.requested;failedOwnerRead.reject(new Error('owner read unavailable'));await failedEnd;
assert.match(node('notice').textContent,/owner read unavailable/);
await refresh();assert.equal(node('end-stopped').disabled,false);
const beforeOwnerRetry=recoveries().length;await node('end-stopped').click();
assert.equal(recoveries().length,beforeOwnerRetry);assert.match(node('notice').textContent,/ended and session released/);

// Auxiliary rendering failures do not overturn confirmed terminal/owner facts.
await resetEnd();endMode.listError=true;await node('end-stopped').click();
assert.match(node('notice').textContent,/ended and session released.*Display refresh failed: list unavailable/);
assert.doesNotMatch(node('notice').textContent,/No action was automatically resent/);

// Navigation interrupts later control writes and discards stale action errors.
await resetEnd();const staleEnd=deferred('POST /api/executions/orphan/cancel'),beforeStale=recoveries().length;
const oldEnd=node('end-stopped').click();await staleEnd.requested;await select('#session=b');const betaNotice=node('notice').textContent;
executions.get('orphan').status='CANCELLING';staleEnd({execution_id:'orphan',cancelled:false});await oldEnd;
assert.equal(recoveries().length,beforeStale);assert.equal(node('notice').textContent,betaNotice);

// Original resume capability remains a secondary action in the Recovery tab.
await resetEnd({},'STARTED');endMode=null;await detail('recovery',/Resume stopped execution/);
assert.match(node('inspector-content').textContent,/Resume stopped execution/);
globalThis.confirm=message=>{recoveryConfirmation=message;return false;};
await node('resume-run').click();assert.match(recoveryConfirmation,/may call models or tools/);
globalThis.confirm=()=>true;
const releaseRecovery=deferred('POST /api/executions/orphan/recover');const beforeLegacy=recoveries().length;
const resume=node('resume-run').click();node('resume-run').click();await releaseRecovery.requested;assert.equal(recoveries().length,beforeLegacy+1);
executions.set('orphan',{...info('orphan',null),status:'SUCCEEDED'});releaseRecovery({execution_id:'orphan'});await resume;await hashChanged;await until('resumed execution readback',()=>node('resume-run')?.disabled);
assert.equal(node('resume-run').disabled,true);tab('overview').click();

// A cancellation conflict reads state without resending; a new click reuses its key.
executions.set('orphan',{...info('orphan',null),status:'STARTED'});await refresh();
await node('stop-run').click();
assert.equal(cancelAttempts,1);assert.match(node('notice').textContent,/Runtime status re-read: STARTED/);
assert.match(node('notice').textContent,/If still needed, choose Stop execution again/);
await node('stop-run').click();
assert.equal(cancelAttempts,2);
const cancels=cancellations().slice(-2);
assert.equal(cancels[0].body.request_id,cancels[1].body.request_id);
assert.match(node('notice').textContent,/terminal outcome is not yet confirmed/);

// Stop feedback follows canonical terminal and session-owner readback, not the request reply.
executions.get('orphan').session_id='a';sessions.get('a').active_execution_id='orphan';
executions.get('orphan').status='CANCELLED';await refresh();
assert.match(node('notice').textContent,/Cancellation confirmed.*release is not yet confirmed/);
sessions.get('a').active_execution_id='a-new';await refresh();
assert.match(node('notice').textContent,/Cancellation confirmed.*Another execution now owns/);
assert.equal(node('stop-run').hidden,true);

// Cancellation is a normal turn outcome rather than a raw API error.
const cancelledTurn={...timeline('a').items[0],status:'CANCELLED',error_code:'EXECUTION_CANCELLED',safe_error_details:{}};
timelineOverrides.set('a',{items:[cancelledTurn],next_cursor:null});await select('#session=a');
assert.match(node('conversation').textContent,/Execution cancelled\./);assert.doesNotMatch(node('conversation').textContent,/EXECUTION_CANCELLED|\{\}/);
timelineOverrides.delete('a');await select('#execution=orphan');

// A terminal snapshot also reconciles a pending Stop notice without manual refresh.
executions.set('orphan',{...info('orphan','a'),status:'STARTED'});sessions.get('a').active_execution_id='orphan';
const stopStream={};streamBlocks.set('orphan',stopStream);await refresh();
await node('stop-run').click();
executions.get('orphan').status='CANCELLED';sessions.get('a').active_execution_id=null;
stopStream.controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('orphan'))+'\n\n'));
stopStream.controller.close();streamBlocks.delete('orphan');await until('confirmed terminal Stop notice',()=>node('notice').textContent.includes('Session released'));
assert.match(node('notice').textContent,/Cancellation confirmed.*Session released/);

// Unrelated errors are not replaced by later cancellation readback.
executions.set('orphan',{...info('orphan','a'),status:'STARTED'});
const unrelatedStream={};streamBlocks.set('orphan',unrelatedStream);await refresh();
await node('stop-run').click();
const unrelated=deferred('GET /api/executions/orphan/models');tab('models').click();await unrelated.requested;
unrelated.reject(new Error('new detail error'));await until('new detail error after Stop',()=>node('notice').textContent.includes('new detail error'));
executions.get('orphan').status='CANCELLED';
const oldNotice=node('notice').textContent;
assert.match(oldNotice,/new detail error/);
tab('overview').click();
unrelatedStream.controller.enqueue(new TextEncoder().encode('event: snapshot\ndata: '+JSON.stringify(executions.get('orphan'))+'\n\n'));
unrelatedStream.controller.close();streamBlocks.delete('orphan');await until('terminal readback preserves unrelated notice',()=>node('connection').textContent==='Observation: Complete');
assert.equal(node('notice').textContent,oldNotice);tab('overview').click();

// A failed cancellation readback must not post its error into a newer selection.
executions.set('orphan',{...info('orphan',null),status:'STARTED'});await refresh();
cancelAttempts=0;
const failedCancelRead=deferred('GET /api/executions/orphan');
const oldCancel=node('stop-run').click();await failedCancelRead.requested;
await select('#session=b');
const newerNotice=node('notice').textContent;
failedCancelRead.reject(new Error('old readback unavailable'));await oldCancel;
assert.equal(node('conversation-title').textContent,'Beta');
assert.equal(node('notice').textContent,newerNotice);

// A late failed Stop response cannot replace another conversation's notice.
executions.set('orphan',{...info('orphan',null),status:'STARTED'});await select('#execution=orphan');
const failedStop=deferred('POST /api/executions/orphan/cancel'),failedStopping=node('stop-run').click();await failedStop.requested;
await select('#session=b');const otherConversationNotice=node('notice').textContent;
failedStop.reject(new Error('old Stop response lost'));await failedStopping;
assert.equal(node('notice').textContent,otherConversationNotice);

// Newer detail errors own the notice even when Stop completes in the same view.
for(const success of [false,true]){
  executions.set('orphan',{...info('orphan',null),status:'STARTED'});await select('#execution=orphan');
  const lateStop=deferred('POST /api/executions/orphan/cancel'),lateStopping=node('stop-run').click();await lateStop.requested;
  const detailFailure=deferred('GET /api/executions/orphan/models');tab('models').click();await detailFailure.requested;
  detailFailure.reject(new Error('new detail error'));await until('current detail failure while Stop pending',()=>node('notice').textContent.includes('new detail error'));const ownedNotice=node('notice').textContent;
  if(success)lateStop({execution_id:'orphan',cancelled:false});else lateStop.reject(new Error('old Stop response lost'));
  await lateStopping;assert.equal(node('notice').textContent,ownedNotice);tab('overview').click();
}

// Failed terminal owner readback cannot report an old Stop into another conversation.
executions.set('orphan',{...info('orphan','a'),status:'STARTED'});await select('#execution=orphan');
await node('stop-run').click();executions.get('orphan').status='CANCELLED';
const staleOwnerRead=deferred('GET /api/sessions/a');node('refresh').click();await staleOwnerRead.requested;
await select('#session=b');const newOwnerNotice=node('notice').textContent;
staleOwnerRead.reject(new Error('old session release readback failed'));await settle();
assert.equal(node('notice').textContent,newOwnerNotice);

// A newer canonical release wins over a failed older owner readback.
executions.set('orphan',{...info('orphan','a'),status:'STARTED'});await select('#execution=orphan');
await node('stop-run').click();executions.get('orphan').status='CANCELLED';
const olderOwnerRead=deferred('GET /api/sessions/a');node('refresh').click();await olderOwnerRead.requested;
const newerOwnerRead=deferred('GET /api/sessions/a');node('refresh').click();await newerOwnerRead.requested;
newerOwnerRead({session:{...sessions.get('a'),active_execution_id:null},timeline:null});await until('newer canonical release readback',()=>node('notice').textContent.includes('Session released'));
assert.match(node('notice').textContent,/Cancellation confirmed.*Session released/);
const settledNotice=node('notice').textContent;
olderOwnerRead.reject(new Error('outdated owner readback failed'));await settle();
assert.equal(node('notice').textContent,settledNotice);

// Exact-ID lookup preserves opaque sessions and distinguishes standalone executions.
const opaque=' ../team/conversation?notes#你好 ';
sessions.set(opaque,{...sessions.get('a'),session_id:opaque,metadata:{title:'Opaque conversation'}});
timelineOverrides.set(opaque,{items:[],next_cursor:null});
node('open-kind').value='session';node('open-id').value=opaque;node('open-form').requestSubmit();await hashChanged;
assert.equal(new URLSearchParams(location.hash.slice(1)).get('session'),opaque);
assert.equal(node('conversation-title').textContent,'Opaque conversation');
node('open-kind').value='execution';node('open-id').value='b-run';node('open-form').requestSubmit();await hashChanged;
assert.equal(new URLSearchParams(location.hash.slice(1)).get('execution'),'b-run');assert.equal(node('page-title').textContent,'Executions');assert.equal(node('composer').hidden,true);

// A committed RUNNING identity can have an intentionally empty prompt envelope.
detailResponses.set('/api/executions/b-run/models',{items:[{execution_id:'b-run',agent_run_seq:1,depth:0,model_request_seq:1,purpose:'agent',status:'RUNNING',model:{},request:{},response:null,content_included:true}],next_cursor:null});
await detail('sdkmodels',/Model input is not committed yet/);
assert.match(node('inspector-content').textContent,/Model input is not committed yet/);
assert.doesNotMatch(node('inspector-content').textContent,/SDK prompt architecture/);

// Former history/trace summaries remain human-readable without an eager trace fetch.
const beforeTrace=calls.filter(call=>call.key.endsWith('/trace')).length;
detailResponses.set('/api/executions/b-run/models',{items:[{execution_id:'b-run',agent_run_seq:1,depth:0,model_request_seq:1,purpose:'agent',status:'SUCCEEDED',model:{model_name:'Recorded model'},duration_ns:1000,usage:{input_tokens:10,output_tokens:4,cache_read_tokens:3,cache_write_tokens:2},request:{messages:[{parts:[{part_kind:'system-prompt',content:'real system prompt'}]}],parameters:{instruction_parts:[{name:'workspace',content:'fixed',dynamic:false}],output_mode:'text'}},content_included:true}],next_cursor:null});
await detail('sdkmodels',/Recorded model · 1.000 us/);
assert.match(node('inspector-content').textContent,/Recorded model · 1.000 us/);
assert.match(node('inspector-content').textContent,/3 cache read \/ 2 cache write/);
assert.match(node('inspector-content').textContent,/SDK prompt architecture/);
assert.match(node('inspector-content').textContent,/System Prompt1 part\(s\) · ~18 chars/);
assert.match(node('inspector-content').textContent,/Fixed Instructions \(F0\/F1\)/);
assert.equal(calls.filter(call=>call.key.endsWith('/trace')).length,beforeTrace);
detailResponses.set('/api/executions/b-run/trace',{items:[{execution_id:'b-run',step_event_seq:1,payload:{kind:'MODEL_RESPONSE',status:'SUCCEEDED',scope:'root',agent_run_seq:1,step_index:0,model_request_seq:1,purpose:'agent',duration_ns:2000000,token_usage:{input_tokens:10,output_tokens:4}}}],next_cursor:null});
await detail('trace',/Read SDK content/);
assert.match(node('inspector-content').textContent,/request #1/);
assert.match(node('inspector-content').textContent,/agent · 2.000 ms · 10 in \/ 4 out/);

// Exact newest ordering is an explicit scan action, never a refresh side effect.
const executionRows=node('list').children;view('executions').click();await until('execution list',()=>node('list').children!==executionRows);
const scans=()=>calls.filter(call=>call.query.recent==='true').length;
assert.equal(scans(),0);
node('list-action').value='recent';node('list-action').onchange();
assert.equal(node('filter-session').disabled,true);
node('filter-form').requestSubmit();node('filter-form').requestSubmit();await until('explicit newest scan',()=>node('list-scope').textContent.includes('scanned visible execution metadata'));assert.equal(scans(),1);
assert.match(node('list-scope').textContent,/scanned visible execution metadata/);
await refresh();assert.equal(scans(),1);
assert.equal(node('list-action').value,'paged');assert.equal(node('filter-session').disabled,false);
node('filter-session').value=opaque;node('filter-form').requestSubmit();await until('session filter results',()=>node('execution-filter-summary').textContent.includes('1 applied'));
assert.equal(calls.filter(call=>call.key==='/api/executions').at(-1).query.session_id,opaque);assert.match(node('execution-filter-summary').textContent,/1 applied/);
const configReads=calls.filter(call=>call.key==='/api/config').length;
await node('settings').click();
assert.equal(calls.filter(call=>call.key==='/api/config').length,configReads+1);
assert.match(node('settings-content').textContent,/Asset root\/workspace\/\.linktools/);
assert.match(node('settings-content').textContent,/Namespaceactual-runtime/);
assert.match(node('settings-content').textContent,/Inspect Runtime status/);node('settings-dialog').close();

// Repeated Settings clicks share the pending read, even after another view updates controls.
const settingsReads=calls.filter(call=>call.key==='/api/config').length;
const pendingSettings=deferred('GET /api/config'),openingSettings=node('settings').click();await pendingSettings.requested;
await select('#session=b');
const repeatedSettings=node('settings').click();
assert.equal(calls.filter(call=>call.key==='/api/config').length,settingsReads+1);
pendingSettings({runtime:{namespace:'fresh-runtime',tenant_id:'actual-tenant',storage:[],metrics:{enabled:false}},read_only:readOnly,capabilities:[]});
await openingSettings;assert.match(node('settings-content').textContent,/Namespacefresh-runtime/);
node('settings-dialog').close();await repeatedSettings;await settle();
assert.equal(node('settings-dialog').open,false,'Completing a repeated click cannot reopen dismissed Settings');
assert.match(node('settings-content').textContent,/Namespacefresh-runtime/);
networkFailures.add('GET /api/config');await node('settings').click();networkFailures.delete('GET /api/config');
assert.equal(node('settings-dialog').open,false);assert.match(node('notice').textContent,/Runtime read unavailable/);
await node('settings').click();assert.equal(node('settings-dialog').open,true);
assert.match(node('settings-content').textContent,/Namespaceactual-runtime/);node('settings-dialog').close();

// Unavailable history cannot hide readable metadata or make refresh show stale values.
unavailableTimelines.add('a');sessions.set('a',{...sessions.get('a'),revision:3,cwd:'old/path',history_quality:'partial',active_execution_id:null});
node('open-kind').value='session';node('open-id').value='a';node('open-form').requestSubmit();await hashChanged;
assert.equal(node('conversation-title').textContent,'Alpha');
assert.match(node('session-details').textContent,/"revision": 3/);
assert.match(node('conversation').textContent,/SESSION_HISTORY_UNAVAILABLE/);
assert.doesNotMatch(node('conversation').textContent,/Ready when you are/);
assert.ok(calls.some(call=>call.key==='/api/sessions/a' && call.query.include_timeline==='false'));
sessions.set('a',{...sessions.get('a'),revision:4,cwd:'new/path',active_execution_id:'other-run'});
await refresh();
assert.match(node('session-details').textContent,/"revision": 4/);
assert.match(node('session-details').textContent,/new\/path/);
assert.match(node('session-details').textContent,/other-run/);
assert.doesNotMatch(node('session-details').textContent,/old\/path/);

// Refresh reconciles controls even when an empty session has no execution.
sessions.set(opaque,{...sessions.get(opaque),status:'OPEN',active_execution_id:null});
node('open-kind').value='session';node('open-id').value=opaque;node('open-form').requestSubmit();await hashChanged;
assert.equal(node('send').disabled,false);
sessions.set(opaque,{...sessions.get(opaque),status:'CLOSED'});
await refresh();
assert.match(node('conversation-meta').textContent,/CLOSED/);
assert.equal(node('send').disabled,true);assert.equal(node('prompt').disabled,true);assert.equal(node('current-status').textContent,'Session CLOSED');
console.log('DOM contracts passed: stale navigation/detail/action, disabled stale controls, uncertain fork, interrupted dialog, repeated submit, metrics navigation');
