// nfLLM UI: vanilla port of the "nfLLM App" mock, talking to ui/server.py -> harness.run -> Ollama.
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = id => document.getElementById(id);
const app = $('app'), msgsEl = $('msgs');
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

// ---- state: conversations live in localStorage; history is the harness's full message list ----
const KEY = 'nfllm.chats.v1';
let chats = JSON.parse(localStorage.getItem(KEY) || '[]');  // [{id, title, history, views}]
let cur = null, busy = false, sel = 0;
const save = () => localStorage.setItem(KEY, JSON.stringify(chats.slice(0, 30)));

// ---- sidebar ----
document.querySelectorAll('[data-toggle]').forEach(b => b.onclick = () => app.classList.toggle('closed'));
if (innerWidth <= 860) app.classList.add('closed');
const closeOnPhone = () => { if (innerWidth <= 860) app.classList.add('closed'); };
$('brand').onclick = $('newChat').onclick = () => { goHome(); closeOnPhone(); };

function renderRecents() {
  const box = $('recents'); box.textContent = '';
  chats.forEach(c => {
    const b = el('button', 'recent' + (cur === c ? ' on' : ''), c.title);
    b.onclick = () => { openChat(c); closeOnPhone(); };
    box.append(b);
  });
}

// ---- views ----
function goHome() {
  cur = null; $('chat').hidden = true; $('home').hidden = false;
  startSmoke(); renderRecents(); $('homeInput').focus();
}
function openChat(c) {
  cur = c; $('home').hidden = true; $('chat').hidden = false; stopSmoke();
  $('title').textContent = c.title; renderMsgs(); renderRecents();
}

// views: one entry per rendered turn: {role:'user', text} | {role:'bot', answer, calls, latency, error}
function renderMsgs() {
  msgsEl.textContent = '';
  cur.views.forEach(v => msgsEl.append(v.role === 'user' ? el('div', 'bubble', v.text) : botView(v)));
  if (busy) msgsEl.append(el('div', 'thinking', 'Reading the situation…'));
  msgsEl.scrollTop = msgsEl.scrollHeight;
  if (innerWidth <= 860) $('chat').scrollTop = msgsEl.scrollHeight;
  renderPanel();
}

function botView(v) {
  const wrap = el('div', 'reply');
  (v.calls || []).forEach(c => wrap.append(toolCard(c)));
  const p = el('p', v.error ? 'err' : '');
  const text = v.error || v.answer || '(no answer: the model ran out of steps)';
  const m = !v.error && text.match(/^(.{3,80}?[.!:])(\s|$)/);  // bold the lead sentence, as in the mock
  if (m) { p.append(el('strong', '', m[1])); p.append(text.slice(m[1].length)); } else p.textContent = text;
  wrap.append(p);
  const acts = el('div', 'actions');
  const copy = el('button', '', 'Copy'); copy.onclick = () => copyText(text, copy);
  const retry = el('button', '', 'Retry'); retry.onclick = () => retryLast(v);
  acts.append(copy, retry);
  if (v.latency != null) acts.append(el('span', '', v.latency.toFixed(1) + 's'));
  wrap.append(acts);
  return wrap;
}

function toolCard(c) {
  const box = el('div', 'tool');
  const head = el('button', 'tool-head'); head.setAttribute('aria-expanded', 'false');
  const bad = c.result && c.result.error;
  head.append(el('span', 'f', 'ƒ'), el('span', 'name', c.name), el('span', 'status' + (bad ? ' bad' : ''), bad ? 'Error' : 'Completed'));
  const chev = el('span', 'chev', '▾'); head.append(chev);
  const body = el('div', 'tool-body'); body.hidden = true;
  body.append(el('div', 'label', 'Parameters'));
  const chips = el('div', 'chips');
  const args = typeof c.args === 'object' && c.args ? c.args : { raw: String(c.args) };
  Object.entries(args).forEach(([k, val]) => { const s = el('span'); s.append(el('b', '', k), ' ' + val); chips.append(s); });
  body.append(chips);
  if (bad) body.append(el('div', 'tool-err', c.result.error));
  head.onclick = () => { body.hidden = !body.hidden; head.setAttribute('aria-expanded', String(!body.hidden)); chev.textContent = body.hidden ? '▾' : '▴'; };
  box.append(head, body);
  return box;
}

function copyText(text, btn) {
  const done = () => { btn.textContent = 'Copied'; setTimeout(() => btn.textContent = 'Copy', 1200); };
  if (navigator.clipboard && isSecureContext) return navigator.clipboard.writeText(text).then(done);
  const t = el('textarea'); t.value = text; document.body.append(t); t.select(); document.execCommand('copy'); t.remove(); done();  // plain-http phone fallback
}

// ---- right panel: latest successful recommend_play result; diagram is fixed for now ----
function latestRanking() {
  if (!cur) return null;
  for (let i = cur.views.length - 1; i >= 0; i--) {
    const calls = cur.views[i].calls || [];
    for (let j = calls.length - 1; j >= 0; j--) if (calls[j].name === 'recommend_play' && calls[j].result && calls[j].result.ranking) return calls[j].result;
  }
  return null;
}
let lastRes = null;
function renderPanel() {
  const res = latestRanking();
  $('panel').hidden = !res; $('chat').classList.toggle('canvas', !!res);
  if (!res) return;
  if (res !== lastRes) { sel = 0; lastRes = res; }
  const rows = res.ranking, now = res.win_prob_now_pct, pick = rows[sel] || rows[0];
  const max = Math.max(...rows.map(r => Math.abs(r.win_prob_added_pct)), 0.1);
  $('selName').textContent = pick.play;
  $('selWp').textContent = ''; $('selWp').append(now.toFixed(1) + '% ', el('i', '', '→'), ' ' + (now + pick.win_prob_added_pct).toFixed(1) + '%');
  $('selSuccLabel').textContent = /field goal/i.test(pick.play) ? 'Make probability' : 'Conversion';
  $('selSucc').textContent = pick.success_pct == null ? '—' : pick.success_pct + '%';
  const box = $('rows'); box.textContent = '';
  rows.forEach((r, i) => {
    const w = Math.abs(r.win_prob_added_pct) / max * 50, pos = r.win_prob_added_pct >= 0, on = i === sel;
    const row = el('div', 'trow' + (on ? ' on' : '')); row.tabIndex = 0; row.setAttribute('role', 'button'); row.setAttribute('aria-pressed', String(on));
    const bar = el('div', 'bar'), fill = el('div');
    fill.style.left = (pos ? 50 : 50 - w) + '%'; fill.style.width = Math.max(w, 1) + '%';
    fill.style.background = pos ? (on ? 'oklch(0.7 0.14 45)' : '#57534e') : '#9f3a2e';
    bar.append(fill);
    const wpa = el('span', 'num', (pos ? (r.win_prob_added_pct > 0 ? '+' : '') : '−') + Math.abs(r.win_prob_added_pct).toFixed(1));
    wpa.style.color = pos ? '#fafaf9' : '#f87171';
    row.append(el('span', 'r', r.rank), el('span', 'p', r.play), bar, wpa, el('span', 'num s', r.success_pct == null ? '—' : r.success_pct + '%'));
    row.onclick = () => { sel = i; renderPanel(); box.children[i].focus(); };
    row.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); row.click(); } };
    box.append(row);
  });
}

// ---- talking to the model ----
async function send(text) {
  if (busy || !text) return;
  if (!cur) {
    cur = { id: Date.now(), title: text.length > 60 ? text.slice(0, 57) + '…' : text, history: [], views: [] };
    chats.unshift(cur); openChat(cur);
  }
  cur.history.push({ role: 'user', content: text });
  cur.views.push({ role: 'user', text });
  await ask(cur);
}

async function ask(c) {
  busy = true; $('chatSend').disabled = true; renderMsgs(); save();
  let view;
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages: c.history }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'HTTP ' + r.status);
    c.history = data.messages;
    view = { role: 'bot', answer: data.answer, calls: data.trace.tool_calls, latency: data.trace.latency_s };
  } catch (e) {
    view = { role: 'bot', error: 'Could not reach the model: ' + e.message };
  }
  c.views.push(view);
  busy = false; $('chatSend').disabled = false; save();
  if (cur === c) renderMsgs();
}

function retryLast(v) {
  if (busy || !cur) return;
  const i = cur.views.indexOf(v);
  if (i < 1) return;
  // drop this reply and everything after it; rebuild history up to the user turn before it
  cur.views = cur.views.slice(0, i);
  const users = cur.views.filter(x => x.role === 'user').length;
  let seen = 0, cut = cur.history.length;
  for (let k = 0; k < cur.history.length; k++) if (cur.history[k].role === 'user' && ++seen === users) { cut = k + 1; break; }
  cur.history = cur.history.slice(0, cut);
  ask(cur);
}

const enterSubmits = (ta, form) => ta.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
enterSubmits($('homeInput'), $('homeForm')); enterSubmits($('chatInput'), $('chatForm'));
$('homeForm').onsubmit = e => {
  e.preventDefault();
  const t = $('homeInput').value.trim() || "4th and goal from their 3, down 4, 45 seconds left in the 4th. What's the call?";
  $('homeInput').value = ''; send(t);
};
$('chatForm').onsubmit = e => { e.preventDefault(); const t = $('chatInput').value.trim(); if (t && !busy) { $('chatInput').value = ''; send(t); } };

// ---- home headline typewriter ----
(function type() {
  const words = ['play', 'down', 'situation'];
  if (calm) { $('typed').textContent = words[0]; return; }
  let w = 0, i = 0, del = false;
  const tick = () => {
    const word = words[w]; let wait = del ? 45 : 95;
    if (!del) { if (++i >= word.length) { del = true; wait = 1600; } }
    else if (--i <= 0) { del = false; w = (w + 1) % words.length; wait = 350; }
    $('typed').textContent = word.slice(0, i);
    setTimeout(tick, wait);
  };
  setTimeout(tick, 500);
})();

// ---- rainbow smoke (ported from the mock) ----
const cv = $('smoke'); let raf = 0, onMove = null;
function stopSmoke() { cancelAnimationFrame(raf); raf = 0; if (onMove) removeEventListener('pointermove', onMove); onMove = null; }
function startSmoke() {
  if (raf) return;
  const ctx = cv.getContext('2d'), R = 0.5, sprites = [];
  for (let i = 0; i < 48; i++) {
    const s = document.createElement('canvas'); s.width = s.height = 128;
    const g = s.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64), hue = i / 48 * 300;
    gr.addColorStop(0, `hsla(${hue},95%,55%,0.18)`); gr.addColorStop(0.45, `hsla(${hue},95%,48%,0.07)`); gr.addColorStop(1, `hsla(${hue},95%,45%,0)`);
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128); sprites.push(s);
  }
  let W = 0, H = 0, P = [], t = 0, E = null;
  const m = { x: -1, y: -1, vx: 0, vy: 0, on: false };
  const resize = () => { const r = cv.getBoundingClientRect(); W = Math.max(1, r.width * R); H = Math.max(1, r.height * R); if (cv.width !== Math.round(W) || cv.height !== Math.round(H)) { cv.width = Math.round(W); cv.height = Math.round(H); } };
  const hueAt = x => Math.max(0, Math.min(47, Math.floor(x / W * 48)));
  const spawn = (x, y, vx, vy, size, life, hue) => { if (P.length < 700) P.push({ x, y, vx, vy, s: size, life, max: life, hue: hue ?? hueAt(x) }); };
  onMove = e => { const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) * R, y = (e.clientY - r.top) * R; if (m.on) { m.vx = x - m.x; m.vy = y - m.y; } m.x = x; m.y = y; m.on = x >= 0 && y >= 0 && x <= W && y <= H; };
  addEventListener('pointermove', onMove);
  const loop = () => {
    resize(); t += 0.008;
    ctx.globalCompositeOperation = 'source-over'; ctx.fillStyle = 'rgba(0,0,0,0.16)'; ctx.fillRect(0, 0, W, H);
    if (!E) E = [0.15, 0.5, 0.85].map((f, j) => ({ x: W * f, y: H * (0.3 + j * 0.2), vx: (j % 2 ? -1 : 1) * (0.9 + j * 0.2), vy: (j === 1 ? -1 : 1) * (0.7 + j * 0.15), h: j * 16 }));
    for (const e of E) {
      e.x += e.vx; e.y += e.vy;
      if (e.x < 20 || e.x > W - 20) { e.vx *= -1; e.x = Math.max(20, Math.min(W - 20, e.x)); e.h = (e.h + 11) % 48; }
      if (e.y < 20 || e.y > H - 20) { e.vy *= -1; e.y = Math.max(20, Math.min(H - 20, e.y)); e.h = (e.h + 11) % 48; }
      for (let k = 0; k < 2; k++) spawn(e.x + (Math.random() - 0.5) * 24, e.y + (Math.random() - 0.5) * 24, -e.vx * 0.15 + (Math.random() - 0.5) * 0.6, -e.vy * 0.15 + (Math.random() - 0.5) * 0.6, 26 + Math.random() * 40, 150 + Math.random() * 110, (e.h + Math.floor(e.x / W * 16)) % 48);
    }
    if (m.on) { const sp = Math.min(Math.hypot(m.vx, m.vy), 40), n = Math.min(3, Math.floor(sp / 6)); for (let i = 0; i < n; i++) spawn(m.x + (Math.random() - 0.5) * 10, m.y + (Math.random() - 0.5) * 10, m.vx * 0.25 + (Math.random() - 0.5), m.vy * 0.25 + (Math.random() - 0.5), 18 + Math.random() * 26, 110 + Math.random() * 80); }
    ctx.globalCompositeOperation = 'screen';
    const next = [];
    for (const p of P) {
      const nx = Math.sin(p.y * 0.012 + t * 3) + Math.cos(p.x * 0.009 - t * 2), ny = Math.cos(p.x * 0.011 + t * 2.5) * 0.6;
      p.vx += nx * 0.03; p.vy += ny * 0.02 - 0.004;
      if (m.on) { const dx = p.x - m.x, dy = p.y - m.y, d2 = dx * dx + dy * dy; if (d2 < 3600) { const f = (1 - d2 / 3600) * 0.18; p.vx += m.vx * f; p.vy += m.vy * f; } }
      p.vx *= 0.97; p.vy *= 0.97; p.x += p.vx; p.y += p.vy; p.s += 0.35; p.life--;
      if (p.life <= 0) continue;
      const cx = p.x / W - 0.5, cy = p.y / H - 0.4, mask = Math.min(1, Math.sqrt(cx * cx * 3 + cy * cy * 9) * 1.2);
      const k = p.life / p.max, a = Math.min(1, (1 - k) * 6) * k * 0.4;
      ctx.globalAlpha = a * (0.35 + 0.65 * mask); ctx.drawImage(sprites[p.hue], p.x - p.s, p.y - p.s, p.s * 2, p.s * 2);
      next.push(p);
    }
    ctx.globalAlpha = 1; P = next; m.vx *= 0.8; m.vy *= 0.8;
    if (!calm) raf = requestAnimationFrame(loop);
  };
  for (let i = calm ? 240 : 1; i > 0; i--) loop(); // reduced motion: one settled still frame
}

// yard-line hash marks for the field diagram
(function hashes() {
  const g = $('hashes'), ys = [365, 385, 405, 425, 465, 485, 505, 525, 565, 585, 605];
  ys.forEach(y => [[6, 22], [372, 390], [610, 628], [978, 994]].forEach(([a, b]) => {
    const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    l.setAttribute('x1', a); l.setAttribute('x2', b); l.setAttribute('y1', y); l.setAttribute('y2', y); g.append(l);
  }));
})();

goHome();
