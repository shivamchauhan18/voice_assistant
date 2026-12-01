const $=id=>document.getElementById(id);
const hints={'Ready':'Start a conversation when you are ready.','Listening':'Speak naturally. I am listening.','Hearing you':'Keep talking. A second of silence submits your voice.','Transcribing':'Turning your speech into text.','Thinking':'Preparing your response.','Speaking':'Listen — the microphone resumes automatically.','Loading models':'Initializing your local models.','Stopping':'Finishing the current operation.','Ended':'Conversation ended. Start again anytime.','Error':'Check the error details and try again.'};
let busy=false,last='',socket;
function render(s){const active=s.active;$('online').classList.add('live');$('connection').textContent='';$('status').textContent=s.status;$('hint').textContent=hints[s.status]||'';$('visual').dataset.state=s.status.toLowerCase().replaceAll(' ','-');$('start').disabled=busy||active;$('end').disabled=busy||!active||s.status==='Stopping';$('clear').disabled=busy||active;$('error').textContent=s.error||'';const key=JSON.stringify([s.history,s.partial]);if(key!==last){last=key;const h=$('history');h.replaceChildren();const messages=[...s.history];if(s.partial)messages.push({role:'assistant',content:s.partial});if(!messages.length){const e=document.createElement('div');e.className='empty';e.textContent='Your conversation will appear here.';h.append(e)}for(const m of messages){const row=document.createElement('div');row.className='message '+(m.role==='user'?'user':'assistant');const label=document.createElement('div');label.className='role';label.textContent=m.role==='user'?'YOU':'VOICE';const bubble=document.createElement('div');bubble.className='bubble';bubble.textContent=m.content;row.append(label,bubble);h.append(row)}h.scrollTop=h.scrollHeight}for(const [id,key] of [['asr','ASR'],['ttft','TTFT'],['latency','Response latency']]){$(id).textContent=Number.isFinite(s.metrics[key])?s.metrics[key].toFixed(2)+'s':'—'}}
function disableControls(){
  for(const id of ['start','end','clear']) $(id).disabled=true;
}

function connect(){
  disableControls();
  const url=new URL('/ws',window.location.href);
  url.protocol=url.protocol==='https:'?'wss:':'ws:';
  socket=new WebSocket(url);

  socket.addEventListener('message',event=>{
    const {state,command,error}=JSON.parse(event.data);
    if(command) busy=false;
    render(state);
    if(error) $('error').textContent=error;
  });

  socket.addEventListener('close',()=>{
    busy=false;
    disableControls();
    $('online').classList.remove('live');
    $('connection').textContent='Disconnected';
    $('error').textContent='Connection lost. Reconnecting…';
    setTimeout(connect,1000);
  });
}

function action(command){
  if(busy||socket.readyState!==WebSocket.OPEN) return;
  busy=true;
  disableControls();
  socket.send(command);
}

$('start').onclick=()=>action('start');
$('end').onclick=()=>action('end');
$('clear').onclick=()=>action('clear');
connect();

// Switching views never starts, stops or resets the backend session.
const tabs=[$('voice-tab'),$('text-tab')];
function selectTab(index, focus=false){
  tabs.forEach((tab,i)=>{tab.setAttribute('aria-selected',String(i===index));tab.tabIndex=i===index?0:-1;$(tab.getAttribute('aria-controls')).hidden=i!==index;});
  if(index===1){const h=$('history');h.scrollTop=h.scrollHeight;}
  if(focus)tabs[index].focus();
}
tabs.forEach((tab,i)=>{tab.addEventListener('click',()=>selectTab(i));tab.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();selectTab(e.key==='Home'?0:e.key==='End'?1:1-i,true);}});});
selectTab(0);

// Theme changes stay in the browser.
const systemTheme=window.matchMedia('(prefers-color-scheme: light)');
function savedTheme(){try{const v=localStorage.getItem('voice-theme');return ['light','dark'].includes(v)?v:null}catch(e){return null}}
function applyTheme(theme){
  document.documentElement.dataset.theme=theme;
  const dark=theme==='dark';
  $('theme-icon').textContent=dark?'☀':'☾';
  $('theme-label').textContent=dark?'Light mode':'Dark mode';
  $('theme-toggle').setAttribute('aria-label',dark?'Switch to light theme':'Switch to dark theme');
  $('theme-toggle').title=dark?'Switch to light theme':'Switch to dark theme';
}
applyTheme(savedTheme()||(systemTheme.matches?'light':'dark'));
$('theme-toggle').addEventListener('click',()=>{const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';applyTheme(theme);try{localStorage.setItem('voice-theme',theme)}catch(e){}});
systemTheme.addEventListener('change',e=>{if(!savedTheme())applyTheme(e.matches?'light':'dark')});
