import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const context = vm.createContext({window: {}, RLTracerMessages: {
  escapeHtml: s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;'),
  renderMessage: () => 'fallback', renderJsonFields: () => ''
}});
for (const name of ['team-messages', 'causal', 'chronological']) {
  vm.runInContext(fs.readFileSync(new URL('../src/rltracer/viz/'+name+'.js', import.meta.url), 'utf8'), context);
  Object.assign(context, context.window);
}
function fixture(items, received) {
  const sends = [0,1].map(id => ({event:'message',source_event_id:id,agent:'a',sender:'a',to:'b',text:'same',timestamp_seconds:id}));
  const read={event:'inbox_read',agent:'b',messages:items,timestamp_seconds:2};
  if(received!==undefined)read.received=received;
  const messages=[{role:'assistant',tool_calls:[{id:'read',function:{name:'read_messages'}}]},
    {role:'tool',tool_call_id:'read',content:JSON.stringify({messages:items})}];
  return [{agents:[{name:'a'},{name:'b'}]},[
    {messages:[],metadata:{society:{events:[...sends,read]}}},
    {messages,metadata:{society:{events:[...sends,read]}}}
  ]];
}
// Explicit IDs disambiguate repeated identical sends, including ID zero.
for (const id of [0,1]) {
 const args=fixture([{from:'a',content:'same',send_event:id}]);
 const html=context.RLTracerCausal.render(...args);
 assert.ok(!html.includes('undefined'));
 assert.ok(!html.includes('could not be aligned'));
 assert.ok(html.includes('Read inbox · 1 messages'));
 assert.ok(html.includes('href="#causal-event-'+id+'">From a'));
 assert.ok(!context.RLTracerChronological.render(...args).includes('No new messages.'));
}
// Old schemas retain ambiguity instead of inventing causal links.
const legacy=context.RLTracerCausal.render(...fixture([{user_id:'a',text:'same'}],1));
assert.ok(legacy.includes('Ambiguous repeated send'));
const missing=context.RLTracerCausal.render(...fixture([{from:'a',content:'same',send_event:99}]));
assert.ok(missing.includes('Send not matched'));
const empty=context.RLTracerCausal.render(...fixture([]));
assert.ok(empty.includes('Read inbox · 0 messages'));
assert.ok(!empty.includes('could not be aligned'));
const mismatch=context.RLTracerCausal.render(...fixture([{from:'a',content:'same',send_event:0}],2));
assert.ok(mismatch.includes('could not be aligned'));
console.log('Inbox schema, counts, repeated-send IDs, empty reads, and mismatch checks passed.');

if (process.argv[2]) {
 const {team,traces}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
 const causal=context.RLTracerCausal.render(team,traces);
 const chrono=context.RLTracerChronological.render(team,traces);
 assert.ok(!causal.includes('undefined messages'));
 assert.ok(!causal.includes('could not be aligned'));
 assert.ok(!causal.includes('Send not matched'));
 assert.ok(!chrono.includes('Read inbox · undefined'));
 console.log('Saved live team: inbox counts and all causal send links verified.');
}

const send = (id,text) => ({id,function:{name:'message',arguments:JSON.stringify({to:'peer',text})}});
const ack = (id,result) => ({role:'tool',tool_call_id:id,content:JSON.stringify(result)});
const delivered = context.RLTracerTeamMessages.deliveredFromHistory([
  {role:'assistant',tool_calls:[send('1','one'),send('2','two'),send('3','rejected'),send('4','unconfirmed')]},
  ack('2',{sent:true}),ack('3',{error:'unavailable'}),ack('1',{sent:true}),ack('1',{sent:true})
], 'worker');
assert.equal(JSON.stringify(delivered.map(e=>[e.sender,e.to,e.text])),
  JSON.stringify([['worker','peer','two'],['worker','peer','one']]));
