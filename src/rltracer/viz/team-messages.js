// Compact inbox presentation used only by the team views.
function chatObject(value) {
  if (typeof value !== 'string') return value;
  try { return JSON.parse(value); } catch { return null; }
}

window.RLTracerTeamMessages = {
  deliveredFromHistory(messages, sender) {
    const pending = new Map();
    const entries = [];
    for (const m of messages) {
      if (m.role === 'assistant') {
        for (const call of m.tool_calls || []) {
          if (call.id && call.function?.name === 'message') {
            pending.set(call.id, chatObject(call.function.arguments));
          }
        }
      } else if (m.role === 'tool' && pending.has(m.tool_call_id)) {
        const args = pending.get(m.tool_call_id);
        pending.delete(m.tool_call_id);
        if (chatObject(m.content)?.sent === true &&
            typeof args?.to === 'string' && typeof args.text === 'string') {
          entries.push({event:'message', sender, to:args.to, text:args.text});
        }
      }
    }
    return entries;
  },
  normalizeInboxItem(item) {
    if (!item || typeof item !== 'object') return item;
    return {...item, user_id: item.user_id ?? item.from, text: item.text ?? item.content};
  },
  inboxCount(event, items) {
    return event.received ?? (Array.isArray(event.messages) ? event.messages.length :
      Array.isArray(items) ? items.length : null);
  },
  fixedLeader(traces, names) {
    const leaders = [...new Set(traces.map(t => t.metadata?.society?.fixed_leader)
      .filter(name => typeof name === 'string' && name.length))];
    return leaders.length === 1 && names.includes(leaders[0]) ? leaders[0] : null;
  },
  leaderBadge(name, leader) {
    return name === leader ? ' <span class="fixed-leader-badge" title="Only this agent’s correctness determines team success">Leader</span>' : '';
  },
  leaderSummary(trace, names) {
    const society = trace.metadata?.society;
    if (typeof society?.fixed_leader === 'string' && names.includes(society.fixed_leader)) {
      const leader = RLTracerMessages.escapeHtml(society.fixed_leader);
      return '<div class="leader-summary"><b>Fixed leader: </b>'+leader+
        ' · Only this agent’s correctness counts toward team success.</div>';
    }
    const discovery = society?.discovery;
    const events = society?.events || [];
    const hasLeader = events.some(e => e.tool === 'select_leader') ||
      trace.messages.some(m => m.role === 'system' && String(m.content).includes('select_leader'));
    if (!hasLeader) return '';
    const name = discovery?.selected_leader;
    const valid = typeof name === 'string' && names.includes(name);
    return '<div class="leader-summary'+(valid ? '' : ' invalid')+'"><b>Final leader: </b>'+
      RLTracerMessages.escapeHtml(String(name ?? 'Not selected')) +
      (valid ? '' : ' · −0.5')+'</div>';
  },
  render(message, {links = [], heading = true, compact = false} = {}) {
    let result;
    try { result = JSON.parse(message.content); } catch (_) { /* ordinary output */ }
    const items = Array.isArray(result?.messages) ? result.messages.map(item => this.normalizeInboxItem(item)) : null;
    if (message.role !== 'tool' || !Array.isArray(items) ||
        (message.name && message.name !== 'read_messages') ||
        !items.every(item => item && typeof item.user_id === 'string' && typeof item.text === 'string')) {
      return RLTracerMessages.renderMessage(message);
    }
    const esc = RLTracerMessages.escapeHtml;
    const messages = items.map((item, index) => {
      const link = links[index];
      const sender = link?.send
        ? '<a href="#causal-event-' + link.send.index + '">From ' + esc(item.user_id) + ' · ↑ #' + (link.send.index + 1) + '</a>'
        : 'From ' + esc(item.user_id);
      const note = link && !link.send
        ? '<small>' + (link.ambiguous ? 'Ambiguous repeated send' : 'Send not matched') + '</small>' : '';
      return '<div class="inbox-item"><div class="inbox-sender">' + sender + '</div><div class="inbox-text">' + (compact ? '' : esc(item.text)) + '</div>' + note + '</div>';
    }).join('');
    return '<section class="compact-inbox">' + (heading ? '<div class="inbox-title">Read messages</div>' : '') +
      (messages || '<div class="inbox-empty">No new messages.</div>') +
      (result.notice ? '<p class="muted">' + esc(String(result.notice)) + '</p>' : '') +
      '<details class="inbox-raw"><summary>Raw result</summary><pre>' + esc(message.content) + '</pre></details></section>';
  }
};
