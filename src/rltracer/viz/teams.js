const el=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let teams=[],selected=null,request=0,loadedTeam=null,loadedTraces=null;
async function api(path){const u=new URL(path,location.origin);const run=new URLSearchParams(location.search).get('run');if(run)u.searchParams.set('run',run);const r=await fetch(u,{cache:'no-store'}),v=await r.json();if(!r.ok||v.error)throw Error(v.error||r.statusText);return v;}
function visibleTeams(){const size=el('agent-count').value;return teams.filter(t=>!size||t.agents.length===Number(size));}
function list(){const query=el('search').value.toLowerCase();el('teams').innerHTML=teams.map((t,i)=>({t,i})).filter(({t})=>visibleTeams().includes(t)&&JSON.stringify(t).toLowerCase().includes(query)).map(({t,i})=>`<button data-team="${i}" class="${selected===t.id?'active':''}"><b>Attempt ${i+1}</b> · ${t.agents.length} agents<br><small>${esc(t.group_id||t.id)}<br>${esc(t.agents.map(a=>a.name).join(', '))}</small></button>`).join('');el('teams').querySelectorAll('button').forEach(b=>b.onclick=()=>show(teams[+b.dataset.team]));}
function message(m){
  const body=RLTracerTeamMessages.render(m);
  if(m.role==='system'||m.role==='user')return '<details class="initial-input"><summary>'+ (m.role==='system'?'Instructions':'Task / input')+'</summary>'+body+'</details>';
  return body;
}
function drawTeam(){
  const t=loadedTeam,traces=loadedTraces;
  if(!t||!traces)return;
  const fixedLeader=RLTracerTeamMessages.fixedLeader(traces,t.agents.map(a=>a.name));
  if(el('view-mode').value==='spawn'){
    RLTracerCausal.mount(document.createElement('div'));
    el('agents').className='spawn-diagram';
    RLTracerSpawnDiagram.render(el('agents'),t,traces);
    return;
  }
  if(el('view-mode').value==='messages'){
    RLTracerCausal.mount(document.createElement('div'));
    const logs=traces.map(trace=>trace.metadata?.society?.events||[]);
    const events=logs.sort((a,b)=>b.length-a.length)[0]||[];
    const entries = [];
    const published = new Set();
    for (const event of events) {
      if (event.event === 'message') {
        const recipients = [...new Set((Array.isArray(event.to) ? event.to : [event.to]).filter(Boolean))];
        const sender = event.sender || event.agent;
        const text = event.text ?? event.content;
        const prev = entries.at(-1);
        if (sender && text && prev?.event === 'message' &&
            sender === (prev.sender || prev.agent) && text === (prev.text ?? prev.content) &&
            prev.to.length && !prev.to.includes('all') && recipients.length &&
            recipients.every(name => name !== 'all' && !prev.to.includes(name))) {
          prev.to.push(...recipients);
        } else {
          entries.push({...event, to: recipients});
        }
      } else if (event.event === 'research_tool' && event.tool === 'publish_evidence') {
        const args = event.arguments || {};
        const record = (event.progress?.evidence || []).find(item =>
          item.id && !published.has(item.id) && item.author === event.agent &&
          item.claim === args.claim && item.url === args.url && (item.quote ?? null) === (args.quote ?? null));
        if (record) {
          published.add(record.id);
          entries.push({sender: event.agent, publication: record});
        }
      }
    }
    const roster = t.agents.map(agent => agent.name);
    let historyCount = 0;
    if (!entries.some(entry => entry.event === 'message')) {
      for (const [i,trace] of traces.entries()) {
        const delivered = RLTracerTeamMessages.deliveredFromHistory(trace.messages, roster[i]);
        historyCount += delivered.length;
        entries.push(...delivered);
      }
    }
    const conversation = entries.map((event, index) => {
      const sender = event.sender || event.agent || 'Unknown sender';
      if (!roster.includes(sender)) roster.push(sender);
      const hue = (roster.indexOf(sender) * 137.508 + 205) % 360;
      if (event.publication) {
        const entry = event.publication;
        const text = String(entry.title || entry.claim || entry.id).replace(/\s+/g, ' ').trim();
        const title = text.length > 72 ? text.slice(0, 71).trimEnd()+'…' : text;
        return '<li class="chat-publication" style="--sender-hue:'+hue+'"><b>'+
          esc(sender)+'</b> submitted to Evidence library ('+esc(title)+')</li>';
      }
      const recipients = Array.isArray(event.to) ? event.to : [event.to];
      const to = recipients.includes('all') ? 'Everyone' :
        recipients.filter(Boolean).join(', ') || 'Unknown recipient';
      return '<li class="chat-row" style="--sender-hue:'+hue+'">' +
        '<div class="chat-meta"><b>'+esc(sender)+'</b><span>→ '+esc(to)+'</span>' +
        '<small>#'+(index+1)+'</small></div><div class="chat-bubble">' +
        esc(event.text ?? event.content ?? '')+'</div></li>';
    });
    el('agents').className = 'messages-view';
    el('agents').innerHTML = entries.length
      ? (historyCount ? '<p class="muted">'+historyCount+' delivered messages, grouped by sender. Cross-agent send times were not recorded.</p>' : '')+
        '<ol class="team-chat" aria-label="Team messages and evidence">'+conversation.join('')+'</ol>'
      : '<p>No messages or evidence publications recorded in this attempt.</p>';
    return;
  }
  if(el('view-mode').value==='chronological'){
    RLTracerCausal.mount(document.createElement('div'));
    el('agents').className='chronological-view';
    el('agents').innerHTML=RLTracerChronological.render(t,traces);
    return;
  }
  if(el('view-mode').value==='causal'){
    el('agents').className='causal-view';
    el('agents').innerHTML='<div class="leader-overview">'+traces.map((trace,i)=>{const summary=RLTracerTeamMessages.leaderSummary(trace,t.agents.map(a=>a.name));return summary?'<div><b>'+esc(t.agents[i].name)+RLTracerTeamMessages.leaderBadge(t.agents[i].name,fixedLeader)+'</b>'+summary+'</div>':'';}).join('')+'</div>'+RLTracerCausal.render(t,traces);
    RLTracerCausal.mount(el('agents'));
    return;
  }
  RLTracerCausal.mount(document.createElement('div'));
  el('agents').className='';
  el('agents').innerHTML=traces.map((trace,i)=>{const a=t.agents[i];return '<section class="agent"><h2>'+esc(a.name)+RLTracerTeamMessages.leaderBadge(a.name,fixedLeader)+'</h2>'+RLTracerTeamMessages.leaderSummary(trace,t.agents.map(a=>a.name))+(a.answer?'<div class="answer"><b>Final answer</b><pre>'+esc(a.answer)+'</pre></div>':'')+'<div class="conversation">'+trace.messages.map(message).join('')+'</div></section>';}).join('');
}
async function show(t){
  const seq=++request;selected=t.id;loadedTeam=null;loadedTraces=null;list();
  el('status').textContent='Loading teammates…';
  el('board').innerHTML='<h1>Team attempt · '+esc(t.id)+'</h1><p class="muted">Prompt group: '+esc(t.group_id)+' · '+t.agents.length+' saved agent traces.</p><div id="agents"></div>';
  try{
    const traces=await Promise.all(t.agents.map(a=>api('/api/trajectories/'+a.id+'?team=1')));
    if(seq!==request)return;
    loadedTeam=t;loadedTraces=traces;
    if (!preferredView) {
      const spawned = traces.some(trace => trace.metadata?.society?.parent_id ||
        trace.messages.some(m => m.tool_calls?.some(c => c.function?.name === 'spawn')));
      el('view-mode').value = spawned ? 'spawn' : 'messages';
    }
    drawTeam();
    el('status').textContent=t.agents.length+' teammates loaded';
  }catch(e){if(seq===request)el('status').textContent=e.message;}
}
async function load(){++request;loadedTeam=null;loadedTraces=null;el('board').innerHTML='<h1>Select a team attempt</h1>';el('status').textContent='Loading team attempts…';try{teams=await api('/api/steps/'+el('steps').value+'/teams?split='+el('split').value);list();el('status').textContent=teams.length+' team attempts';const visible=visibleTeams();const requested=initialAttempt;initialAttempt=null;
    const team=visible.find(t=>t.id===selected)||(requested?null:visible[0]);
    if(requested&&!team){el('board').innerHTML='<h1>Attempt unavailable at this step</h1><p>Select another attempt from the list.</p>';return;}if(team)await show(team);else if(!visible.length)el('board').innerHTML='<h1>No team attempts in this split</h1><p>Use Original Explorer for individual trajectories or runs without team metadata.</p>';}catch(e){el('status').textContent=e.message;}}
const params=new URLSearchParams(location.search);
let initialAttempt=params.get('attempt');
selected=initialAttempt;
let preferredView = [...el('view-mode').options].find(option=>option.value===params.get('view'))?.value;
if(preferredView) el('view-mode').value=preferredView;
if(['2','4','8','16'].includes(params.get('agents')))el('agent-count').value=params.get('agents');
el('agent-count').onchange=()=>{selected=null;list();const t=visibleTeams()[0];if(t)show(t);else el('board').innerHTML='<h1>No groups with this agent count</h1>';const u=new URL(location.href);if(el('agent-count').value)u.searchParams.set('agents',el('agent-count').value);else u.searchParams.delete('agents');history.replaceState(null,'',u);};
if(['train','eval'].includes(params.get('split')))el('split').value=params.get('split');
let initialStep=params.get('step');
async function refresh(){try{const steps=await api('/api/steps?split='+el('split').value),old=el('steps').value||initialStep;initialStep=null;el('steps').innerHTML=steps.map(s=>`<option>${s.number}</option>`).join('');if(steps.some(s=>String(s.number)===old))el('steps').value=old;else if(steps.length)el('steps').value=steps[steps.length-1].number;if(steps.length)await load();else{teams=[];list();el('board').innerHTML='<h1>No saved rollouts in this split</h1>';el('status').textContent='Waiting for saved rollouts';}}catch(e){el('status').textContent=e.message;}}
el('explorer-link').onclick=e=>{e.preventDefault();const target=new URL('/explorer',location.origin);if(params.get('run'))target.searchParams.set('run',params.get('run'));if(el('steps').value)target.searchParams.set('step',el('steps').value);target.searchParams.set('split',el('split').value);location.assign(target.href);};
el('steps').onchange=load;el('split').onchange=()=>{selected=null;refresh();};el('refresh').onclick=refresh;el('search').oninput=list;
async function initialize(){
  if(!['train','eval'].includes(params.get('split'))){
    try{
      const current=await api('/api/steps?split='+el('split').value);
      if(!current.length){
        const other=el('split').value==='train'?'eval':'train';
        if((await api('/api/steps?split='+other)).length)el('split').value=other;
      }
    }catch(e){el('status').textContent=e.message;}
  }
  await refresh();
}
initialize();

el('view-mode').onchange=()=>{ preferredView=el('view-mode').value; drawTeam(); };
