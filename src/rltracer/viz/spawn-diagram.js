// Per-agent conversation order plus links established by recorded tool results.
window.RLTracerSpawnDiagram = (() => {
  function object(value) {
    if (typeof value === 'string') {
      try { value = JSON.parse(value); } catch { return {}; }
    }
    return value && typeof value === 'object' ? value : {};
  }

  function layout(nodes, edges) {
    const pending = nodes.map(() => 0), next = nodes.map(() => []);
    for (const [from, to] of edges) {
      pending[to]++;
      next[from].push(to);
    }
    const queue = nodes.filter(n => !pending[n.id]).map(n => n.id);
    for (const n of nodes) n.row = 0;
    for (const id of queue) {
      for (const to of next[id]) {
        nodes[to].row = Math.max(nodes[to].row, nodes[id].row + 1);
        if (--pending[to] === 0) queue.push(to);
      }
    }
    return queue.length === nodes.length;
  }

  function build(team, traces) {
    const nodes = [], edges = [], links = [], forks = [], reports = [];
    const lanes = team.agents.map(a => a.name);
    for (const [lane, trace] of traces.entries()) {
      const messages = trace.messages || [];
      const replies = new Map(messages.filter(m => m.role === 'tool' && m.tool_call_id)
        .map(m => [m.tool_call_id, m]));
      let previous, turn = 0;
      function add(kind, label, details) {
        const node = {id: nodes.length, lane, kind, label, details};
        nodes.push(node);
        if (previous !== undefined) edges.push([previous, node.id]);
        previous = node.id;
        return node.id;
      }
      for (const msg of messages) {
        if (msg.role !== 'assistant') continue;
        add('turn', 'Turn ' + (++turn), msg);
        for (const call of msg.tool_calls || []) {
          const name = call.function?.name || 'tool';
          const reply = replies.get(call.id), result = object(reply?.content);
          const step = add(name === 'wait' ? 'wait' : 'tool', name,
            {call, result: reply || 'No recorded reply'});
          if (name === 'spawn' && typeof result.agent_id === 'string' && !result.error) {
            forks.push([step, result.agent_id]);
            // Blocking spawn returns a completed report. Async spawn returns only the ID.
            if (result.status) reports.push([result.agent_id, add('return', 'Spawn returned', result)]);
          }
          if (name === 'wait' && reply) add('return', result.reason || 'Wait returned', result);
          if (name === 'read_submissions' && Array.isArray(result.submissions)) {
            for (const r of result.submissions) if (r) reports.push([r.agent_id || r.from, step]);
          }
        }
      }
    }
    const first = new Map(), last = new Map();
    for (const n of nodes) {
      const agent = lanes[n.lane];
      if (!first.has(agent)) first.set(agent, n.id);
      last.set(agent, n.id);
    }
    for (const [from, child] of forks) {
      if (first.has(child)) links.push([from, first.get(child), 'fork']);
    }
    for (const [child, to] of reports) {
      if (last.has(child)) links.push([last.get(child), to, 'report']);
    }
    const consistent = layout(nodes, edges.concat(links));
    if (!consistent) {
      links.length = 0;
      layout(nodes, edges);
    }
    return {lanes, nodes, edges, links, consistent};
  }

  function render(container, team, traces) {
    const graph = build(team, traces);
    const {lanes, nodes, edges, links} = graph;
    const esc = s => RLTracerMessages.escapeHtml(String(s)).replaceAll('"','&quot;');
    const x = n => 100 + n.lane * 185, y = n => 60 + n.row * 42;
    const height = nodes.reduce((h,n) => Math.max(h,y(n)+28), 96);
    const width = lanes.length * 185 + 15;
    const line = ([a,b,kind]) => {
      const s = nodes[a], t = nodes[b], mid = (y(s)+y(t))/2;
      return '<path class="'+(kind || 'sequence')+'" d="M '+x(s)+' '+y(s)+' C '+x(s)+' '+mid+' '+x(t)+' '+mid+' '+x(t)+' '+y(t)+'"/>';
    };
    const shapes = nodes.map(n => {
      const shape = n.kind === 'turn' ? '<ellipse rx="37" ry="13"/>' : '<rect x="-73" y="-13" width="146" height="26" rx="4"/>';
      return '<g class="diagram-node '+n.kind+'" transform="translate('+x(n)+' '+y(n)+')" role="button" tabindex="0" data-node="'+n.id+'" aria-label="'+esc(lanes[n.lane]+' '+n.label)+'">'+shape+'<text dy="4">'+esc(n.label)+'</text></g>';
    });
    const forks = links.filter(link => link[2] === 'fork');
    const jumps = forks.map(([from,to]) => '<button data-jump="'+from+'">'+
      esc(lanes[nodes[from].lane])+' → '+esc(lanes[nodes[to].lane])+'</button>').join('');
    container.innerHTML = '<p>Read down each agent’s lane. Blue branches show spawns, green links show reports received, and amber marks waits and returns. Spacing shows order only. Select a node to inspect its contents.</p>'+
      (graph.consistent?'':'<p>Conflicting cross-agent links were omitted.</p>')+
      '<div class="diagram-inspector"><details><summary>Selected node</summary><pre></pre></details></div>'+
      (forks.length ? '<nav aria-label="Jump to fork" class="diagram-jumps"><button data-jump="0">Start</button>'+jumps+'</nav>' : '')+
      '<div class="diagram-scroll"><div class="diagram-headings" style="width:'+width+'px">'+
      lanes.map(name=>'<b>'+esc(name)+'</b>').join('')+'</div><svg aria-label="Spawn diagram" width="'+width+'" height="'+height+'">'+
      edges.map(line).join('')+links.map(line).join('')+shapes.join('')+'</svg></div>';
    function inspect(event) {
      if (event.type === 'keydown' && !['Enter',' '].includes(event.key)) return;
      const target = event.target.closest('[data-node]');
      if (!target) return;
      event.preventDefault();
      const n = nodes[Number(target.dataset.node)];
      const panel = container.querySelector('details');
      panel.querySelector('summary').textContent = lanes[n.lane]+' · '+n.label;
      panel.querySelector('pre').textContent = JSON.stringify(n.details,null,2);
      panel.open = true;
    }
    const scroller = container.querySelector('.diagram-scroll');
    function jump(id) {
      const node = nodes[id];
      scroller.scrollTop = Math.max(0, y(node) - 80);
      scroller.scrollLeft = Math.max(0, x(node) - scroller.clientWidth / 3);
    }
    for (const button of container.querySelectorAll('[data-jump]')) {
      button.onclick = () => jump(Number(button.dataset.jump));
    }
    if (forks.length) jump(forks[0][0]);
    const svg = container.querySelector('svg');
    svg.onclick = inspect;
    svg.onkeydown = inspect;
  }
  return {build, render};
})();
