'use strict';
const $ = id => document.getElementById(id);
const wait = ms => new Promise(resolve => setTimeout(resolve,ms));
const fmt = n => n.toLocaleString('es-AR');
if(location.pathname==='/embed') document.body.classList.add('embed');
const stageFull=$('stage-full');
if(stageFull && document.fullscreenEnabled){
  stageFull.hidden=false;
  stageFull.onclick=()=>document.fullscreenElement
    ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  document.addEventListener('fullscreenchange',()=>{
    stageFull.title=document.fullscreenElement?'Salir de pantalla completa':'Pantalla completa';
    stageFull.setAttribute('aria-label',stageFull.title);
  });
}

function setStatus(connected){
  const status=$('status');
  if(!status) return;
  status.classList.toggle('online',connected);
  status.textContent=connected?'En vivo':'Reconectando';
}

function drawQuestions(responses){
  const box=$('questions');
  const rows=responses.map(({name,status,prompt,reply})=>{
    const row=document.createElement('article');
    const author=document.createElement('strong');
    const question=document.createElement('p');
    const state={waiting:'En cola',running:'Generando',error:'Interrumpida'}[status];
    author.textContent=state ? name+' · '+state : name;
    question.textContent=prompt;
    row.append(author,question);
    if(reply){
      const answer=document.createElement('p');
      answer.textContent=reply;
      row.append(answer);
    }
    return row;
  });
  box.hidden=!rows.length;
  box.replaceChildren(...rows);
}
function draw(data){
  setStatus(true);
  $('count').textContent=fmt(data.players)+(data.players===1?' participante':' participantes');
  $('total').textContent=fmt(data.tokens);
  $('answers').textContent=fmt(data.answers);
  $('queue').textContent=fmt(data.waiting);
  $('activity').classList.toggle('working',!!data.active);
  const audience=data.running_count>1?fmt(data.running_count)+' personas':data.active;
  $('activity').textContent=data.active?'Generando para '+audience+
    (data.live?' · ≈'+fmt(data.live)+' tokens':'…'):'Esperando preguntas';
  $('empty').hidden=!!data.players;
  const entries=data.ranking.map((p,i)=>{
    const row=document.createElement('li');
    row.className='rank'+(i+1)+(p.active?' active':'');
    for(const value of [String(i+1).padStart(2,'0'),p.name,fmt(p.tokens)]){
      const cell=document.createElement('span');
      cell.textContent=value; row.append(cell);
    }
    if(p.active||p.queued){
      const note=document.createElement('em');
      note.textContent=p.active?'En vivo':'En cola';
      row.children[1].append(note);
    }
    return row;
  });
  $('ranking').replaceChildren(...entries);
  // Both projectors show the conversation in the adjacent dashboard.
  if($('questions') && location.pathname!=='/embed') drawQuestions(data.responses || []);
}
async function get(path) {
  const ctrl=new AbortController();
  const timer=setTimeout(()=>ctrl.abort(),22000);
  try{
    const r=await fetch(path,{signal:ctrl.signal});
    if(!r.ok) throw new Error('offline');
    return await r.json();
  }finally{clearTimeout(timer)}
}
async function run(){
  const lan=new URLSearchParams(location.search).has('lan')?'?lan=1':'';
  let info, version=-1, refresh=0;
  while(true){
    try{
      if(!info || Date.now()>=refresh){
        const next=await get('/invitation'+lan);
        if(next.url!==info?.url){
          const online=next.url.startsWith('https://');
          document.querySelector('.invite p').textContent=online?
            'Escaneá el QR desde cualquier red. Si aparece ngrok, tocá Visit Site.':
            'Conectate al mismo Wi-Fi y escaneá el QR.';
          $('join-link').querySelector('img').src='/qr.png'+(lan||'?')+(lan?'&':'')+'v='+Date.now();
        }
        info=next;
        refresh=Date.now()+10000;
        $('join-link').href=info.url;
        if($('copy')) $('copy').onclick=async()=>{
          try{
            await navigator.clipboard.writeText(info.url);
            $('copy').textContent='Enlace copiado';
            setTimeout(()=>{$('copy').textContent='Copiar enlace'},1800);
          }catch{window.prompt('Enlace de la demo',info.url)}
        };
      }
      const data=await get('/results?v='+version);
      draw(data);version=data.version;
      await wait(info.mirror?900:250);
    }catch{
      setStatus(false);
      $('activity').textContent='Sin señal del ranking';
      await wait(2000);
    }
  }
}
run();
