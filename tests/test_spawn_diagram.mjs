import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const context = vm.createContext({window:{}});
vm.runInContext(fs.readFileSync(new URL('../src/rltracer/viz/spawn-diagram.js', import.meta.url),'utf8'),context);
const {build} = context.window.RLTracerSpawnDiagram;
const call = (id,name) => ({role:'assistant',tool_calls:[{id,function:{name}}]});
const reply = (id,data) => ({role:'tool',tool_call_id:id,content:JSON.stringify(data)});
const team = {agents:[{name:'parent'},{name:'child'}]};
const child = {messages:[call('s','submit'),reply('s',{submitted:true})]};
const parent = {messages:[call('f','spawn'),reply('f',{agent_id:'child'}),
  call('w','wait'),reply('w',{reason:'inbox'}),call('r','read_submissions'),
  reply('r',{submissions:[{agent_id:'child'}]})]};
const graph = build(team,[parent,child]);
assert.equal(graph.consistent,true);
assert.equal(graph.links.map(e=>e[2]).join(','),'fork,report');
for (const [a,b] of [...graph.links,...graph.edges]) assert.ok(graph.nodes[a].row < graph.nodes[b].row);
assert.ok(graph.nodes.some(n=>n.kind==='return' && n.label==='inbox'));
assert.equal(build(team,[{messages:[call('x','spawn'),reply('x',{error:'limit'})]},child]).links.length,0);
const sync = build(team,[{messages:[call('f','spawn'),reply('f',{agent_id:'child',status:'submitted'})]},child]);
assert.ok(sync.nodes.some(n=>n.label==='Spawn returned'));
assert.equal(sync.links.length,2);

const compact = context.window.RLTracerSpawnDiagram.compact(graph);
assert.ok(compact.nodes.length < graph.nodes.length);
assert.equal(compact.links.length, graph.links.length);
assert.equal(compact.nodes.flatMap(n => n.items).length, graph.nodes.length);
assert.ok(compact.nodes.some(n => n.kind === 'wait' && n.label.includes('1 wait')));
for (const [a,b] of [...compact.links,...compact.edges]) assert.ok(compact.nodes[a].row < compact.nodes[b].row);
