// Recorded elapsed time, not causal layers. Missing state remains unknown.
window.RLTracerChronological = {
 render(team,traces) {
  const esc=x=>RLTracerMessages.escapeHtml(String(x??''));
  const logs=traces.map(t=>t.metadata?.society?.events).filter(Array.isArray);
  const events=(logs.sort((a,b)=>b.length-a.length)[0]||[]).map((e,i)=>({...e,_index:i}));
  const timed=events.filter(e=>typeof e.timestamp_seconds==='number'&&Number.isFinite(e.timestamp_seconds));
  if(!timed.length)return '<p>No elapsed timestamps are recorded for this team. Use the causal timeline or agent conversations.</p>';
  timed.sort((a,b)=>a.timestamp_seconds-b.timestamp_seconds||a._index-b._index);
  const names=team.agents.map(a=>a.name), states=new Map(names.map(n=>[n,{label:'No activity recorded',since:null}]));
  const sends=new Map(events.filter(e=>e.event==='message').map(e=>[e.source_event_id,e]));
  const clock=t=>t.toFixed(2)+' s';
  const set=(e,label)=>states.set(e.agent||e.sender,{label,since:e.timestamp_seconds});
  let rows='';
  for(const e of timed){
   const who=e.agent||e.sender;if(!names.includes(who))continue;
   let title='',body='',cls='',next=null;
   switch(e.event){
    case 'generation_start':title='Inference requested';cls='inference';set(e,'Inference pending');break;
    case 'generation_end':title='Inference returned';cls='inference';body=typeof e.duration_seconds==='number'?esc(e.duration_seconds.toFixed(2))+' s elapsed':'';next='Between actions';break;
    case 'tool_start':title='Tool started · '+e.tool;cls='tool';set(e,e.tool==='check_proof'||e.tool==='check_lemma'?'Checking proof':'Tool: '+e.tool);break;
    case 'tool_end':title='Tool returned · '+e.tool;cls='tool';body=typeof e.duration_seconds==='number'?esc(e.duration_seconds.toFixed(2))+' s elapsed':'';next='Between actions';break;
    case 'message':title='Sent → '+e.to;cls='sent';body='<div class="chrono-message">'+esc(e.text)+'</div>';next='Between actions';break;
    case 'inbox_read': {
     const received=RLTracerTeamMessages.inboxCount(e);
     title='Read inbox · '+(received ?? 'unknown');cls='read';
     body=(e.messages||[]).map(m=>{const send=sends.get(m.send_event);return send?'<a href="#chrono-event-'+send._index+'">← '+esc(m.from||m.user_id)+' · message #'+send.source_event_id+'</a>':'<span>From '+esc(m.from||m.user_id)+' · send not linked</span>';}).join('<br>');
     if(received===0)body='No new messages.';
     else if(!e.messages)body='Read payload unavailable; see agent conversation.';
     next='Between actions';break;
    }
    case 'agent_wait':title='Wait → '+(e.to||'any teammate');cls='wait';set(e,'Waiting for '+(e.to||'any teammate'));break;
    case 'agent_wait_end':title='Wait ended · '+(e.reason||'returned');cls='wait';body=typeof e.waited_ms==='number'?'Actually waited '+esc(e.waited_ms.toFixed(1))+' ms':'';next='Between actions';break;
    case 'wait_budget_exhausted':title='Wait budget exhausted';cls='wait';next='Between actions';break;
    case 'message_interrupt':title='Interrupted · new message at chunk boundary';cls='wait';next='Notification pending';break;
    case 'message_resume':title='Resuming with inbox notification';cls='inference';next='Between actions';break;
    case 'finished':title='Finished · '+(e.reason||'');cls='finished';next='Finished';break;
    default:continue;
   }
   if(next)set(e,next);
   rows+='<div class="chrono-time">'+clock(e.timestamp_seconds)+'</div>'+names.map(n=>{
    const state=states.get(n);
    if(n===who)return '<div class="chrono-cell"><article class="chrono-card '+cls+'" id="chrono-event-'+e._index+'"><b>'+esc(title)+'</b>'+(body?'<div>'+body+'</div>':'')+'</article></div>';
    const duration=state.since===null?'':' · '+Math.max(0,e.timestamp_seconds-state.since).toFixed(1)+'s';
    return '<div class="chrono-cell chrono-state">'+esc(state.label+duration)+'</div>';
   }).join('');
  }
  return '<p class="causal-note">Chronological event order · elapsed time since this team started. Row spacing is not proportional to time. Messages appear once at send time; inbox reads link back to them. Inference pending includes queue/network time. Waiting is shown only when explicitly recorded; between-actions time is not inferred inactivity.</p><div class="chrono-grid" style="--lanes:'+names.length+'"><div class="chrono-heading">Elapsed</div>'+names.map(n=>'<div class="chrono-heading">'+esc(n)+'</div>').join('')+rows+'</div>';
 }
};
