/* ORION operations console — single-page UI. No build step, no outside libraries. Every text that comes from the
   cluster (log lines, events, LLM answers) goes through esc() before it is put into the page. */
'use strict';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
async function api(p) {
  const r = await fetch(p, { cache: 'no-store' });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error || (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
  return r.json();
}
const S = { status: null, ver: null, now: Date.now() / 1000, page: 'overview', arg: null, busy: false,
  logs: { q: '', range: '900', from: null, to: null, errorsOnly: false, tail: true, open: new Set(), tab: 'lines' },
  metrics: { range: 'run' } };

// ---------------------------------------------------------------- formatting
const pad = n => String(n).padStart(2, '0');
function hms(ts) { if (ts == null) return '–'; const d = new Date(ts * 1000); return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`; }
function hm(ts) { const d = new Date(ts * 1000); return `${pad(d.getHours())}:${pad(d.getMinutes())}`; }
function dateStr(ts) { const d = new Date(ts * 1000); return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }); }
const tzName = (() => { const o = -new Date().getTimezoneOffset(); const s = o >= 0 ? '+' : '-'; return `UTC${s}${pad(Math.floor(Math.abs(o) / 60))}:${pad(Math.abs(o) % 60)}`; })();
const sec = v => v == null ? '–' : `${(+v).toFixed(Math.abs(v) >= 100 ? 0 : 1)} s`;
const rel = v => v == null ? '–' : `t${v < -0.05 ? '−' : '+'}${sec(Math.abs(v))}`;
const pct = v => v == null ? '–' : `${(100 * v).toFixed(1)}%`;
function ago(ts) { const d = S.now - ts; if (d < 60) return `${Math.max(0, d | 0)} s ago`; if (d < 3600) return `${(d / 60) | 0} min ago`; return `${(d / 3600).toFixed(1)} h ago`; }
const FAULT_LABEL = r => r ? `${esc(r.what)} · ${esc(r.target)}` : '';

// ---------------------------------------------------------------- charts (SVG)
const tip = $('#tip');
function showTip(e, html) { tip.innerHTML = html; tip.hidden = false; const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8); tip.style.left = x + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }
function hideTip() { tip.hidden = true; }

function axisTicks(x0, x1, n, fmt) {
  const span = x1 - x0, steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];
  const st = steps.find(s => span / s <= n) || steps[steps.length - 1];
  const out = []; for (let t = Math.ceil(x0 / st) * st; t <= x1; t += st) out.push(t);
  return out.map(t => ({ t, l: fmt(t) }));
}
function niceMax(v) { if (v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p; return 10 * p; }

/* lineChart: {x0,x1,series:[{name,color,pts:[[x,y]],step,area}],yMin,yMax,yFmt,xFmt,bands:[{t0,t1,label,color}],marks:[{t,label,color}],height} */
function lineChart(el, o) {
  const W = Math.max(320, el.clientWidth || 800), H = o.height || 180, L = 46, R = 12, T = 10, B = 22;
  const all = o.series.flatMap(s => s.pts.map(p => p[1])).filter(v => v != null);
  const yMin = o.yMin ?? 0, yMax = o.yMax ?? niceMax(Math.max(...all, 0) * 1.1 || 1);
  const xs = t => L + (t - o.x0) / ((o.x1 - o.x0) || 1) * (W - L - R), ys = v => T + (1 - (v - yMin) / ((yMax - yMin) || 1)) * (H - T - B);
  const xf = o.xFmt || hm, yf = o.yFmt || (v => (+v).toFixed(0));
  let g = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"><g class="grid">`;
  for (let i = 0; i <= 4; i++) { const v = yMin + (yMax - yMin) * i / 4, y = ys(v); g += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 6}" y="${y + 3}" text-anchor="end">${esc(yf(v))}</text>`; }
  for (const k of axisTicks(o.x0, o.x1, 8, xf)) g += `<text x="${xs(k.t)}" y="${H - 6}" text-anchor="middle">${esc(k.l)}</text>`;
  g += `</g>`;
  for (const b of o.bands || []) { const a = Math.max(o.x0, b.t0), z = Math.min(o.x1, b.t1); if (z <= a) continue;
    g += `<rect x="${xs(a)}" y="${T}" width="${Math.max(1, xs(z) - xs(a))}" height="${H - T - B}" fill="${b.color || 'rgba(239,68,68,.10)'}"/>` +
      (b.label ? `<text x="${xs(a) + 3}" y="${T + 10}" fill="#fca5a5">${esc(b.label)}</text>` : ''); }
  for (const s of o.series) {
    const pts = s.pts.filter(p => p[1] != null && p[0] >= o.x0 - 1 && p[0] <= o.x1 + 1); if (!pts.length) continue;
    let d = '';
    pts.forEach((p, i) => { const x = xs(p[0]), y = ys(p[1]); if (!i) d += `M${x},${y}`; else if (s.step) d += `H${x}V${y}`; else d += `L${x},${y}`; });
    if (s.area) g += `<path d="${d}V${ys(yMin)}H${xs(pts[0][0])}Z" fill="${s.color}" opacity=".13"/>`;
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.6"/>`;
  }
  for (const m of o.marks || []) { if (m.t < o.x0 || m.t > o.x1) continue; const x = xs(m.t);
    g += `<line x1="${x}" x2="${x}" y1="${T}" y2="${H - B}" stroke="${m.color || '#94a3b8'}" stroke-dasharray="${m.dash || '3 3'}"/>` +
      (m.label ? `<text x="${x + 3}" y="${T + 20 + (m.row || 0) * 11}" fill="${m.color || '#94a3b8'}">${esc(m.label)}</text>` : ''); }
  g += `<line class="xh" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="#475569" visibility="hidden"/></svg>`;
  el.innerHTML = g;
  const svg = el.firstChild, xh = $('.xh', svg);
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width; if (px < L || px > W - R) { hideTip(); xh.setAttribute('visibility', 'hidden'); return; }
    const t = o.x0 + (px - L) / (W - L - R) * (o.x1 - o.x0); xh.setAttribute('x1', px); xh.setAttribute('x2', px); xh.setAttribute('visibility', 'visible');
    let h = `<b>${esc((o.tipX || xf)(t))}</b>`;
    for (const s of o.series) { let best = null; for (const p of s.pts) { if (p[0] <= t) best = p; else break; } if (best && best[1] != null) h += `<div><i style="display:inline-block;width:8px;height:8px;background:${s.color};margin-right:6px"></i>${esc(s.name)}: <b>${esc(yf(best[1]))}</b></div>`; }
    showTip(e, h);
  });
  svg.addEventListener('mouseleave', () => { hideTip(); xh.setAttribute('visibility', 'hidden'); });
}

/* stripChart: probe rounds as coloured ticks per lane. {x0,x1,lanes:[{name,pts:[[t,ok,detail]]}],marks,bands,xFmt,tipX} */
function stripChart(el, o) {
  const W = Math.max(320, el.clientWidth || 800), lh = 22, L = 130, R = 12, T = 6, B = 22, H = T + lh * o.lanes.length + B;
  const xs = t => L + (t - o.x0) / ((o.x1 - o.x0) || 1) * (W - L - R), xf = o.xFmt || hm;
  let g = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (const b of o.bands || []) { const a = Math.max(o.x0, b.t0), z = Math.min(o.x1, b.t1); if (z <= a) continue;
    g += `<rect x="${xs(a)}" y="${T}" width="${Math.max(1, xs(z) - xs(a))}" height="${lh * o.lanes.length}" fill="${b.color || 'rgba(239,68,68,.08)'}"/>` +
      (b.label ? `<text x="${xs(a) + 3}" y="${H - B + 12}" fill="#fca5a5">${esc(b.label)}</text>` : ''); }
  o.lanes.forEach((ln, i) => {
    const y = T + i * lh; g += `<text x="${L - 8}" y="${y + 14}" text-anchor="end">${esc(ln.name)}</text>`;
    const pts = ln.pts; for (let j = 0; j < pts.length; j++) { const p = pts[j], nx = j + 1 < pts.length ? pts[j + 1][0] : p[0] + 2;
      if (p[0] > o.x1 || nx < o.x0) continue; const x = xs(Math.max(o.x0, p[0])), w = Math.max(1, xs(Math.min(o.x1, nx)) - x - .3);
      g += `<rect x="${x}" y="${y + 3}" width="${w}" height="${lh - 7}" fill="${p[1] ? '#16a34a' : '#dc2626'}" opacity="${p[1] ? .75 : .95}"/>`; }
  });
  if (!o.bands?.some(b => b.label)) for (const k of axisTicks(o.x0, o.x1, 8, xf)) g += `<text x="${xs(k.t)}" y="${H - 6}" text-anchor="middle">${esc(k.l)}</text>`;
  else for (const k of axisTicks(o.x0, o.x1, 8, xf)) g += `<text x="${xs(k.t)}" y="${H - 1}" text-anchor="middle" opacity=".7">${esc(k.l)}</text>`;
  for (const m of o.marks || []) { if (m.t < o.x0 || m.t > o.x1) continue; const x = xs(m.t);
    g += `<line x1="${x}" x2="${x}" y1="${T - 4}" y2="${T + lh * o.lanes.length + 2}" stroke="${m.color || '#e2e8f0'}" stroke-width="1.4" stroke-dasharray="${m.dash || ''}"/>`; }
  g += `</svg>`;
  el.innerHTML = g;
  const svg = el.firstChild;
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width, py = (e.clientY - r.top) * H / r.height;
    const i = Math.floor((py - T) / lh); if (px < L || i < 0 || i >= o.lanes.length) { hideTip(); return; }
    const t = o.x0 + (px - L) / (W - L - R) * (o.x1 - o.x0); let best = null; for (const p of o.lanes[i].pts) { if (p[0] <= t) best = p; else break; }
    const near = (o.marks || []).filter(m => Math.abs(xs(m.t) - px) < 5).map(m => `<div style="color:${m.color}">▍${esc(m.label)}</div>`).join('');
    showTip(e, `<b>${esc((o.tipX || xf)(t))}</b><div>${esc(o.lanes[i].name)}: ${best ? (best[1] ? '<span class="ok">OK</span>' : '<span class="bad">FAIL</span>') + ' ' + esc(best[2] ?? '') : '–'}</div>${near}`);
  });
  svg.addEventListener('mouseleave', hideTip);
}

/* barChart: stacked log levels. {x0,x1,size,buckets:[{t,error,warn,info}],onPick(t0,t1)} */
function barChart(el, o) {
  const W = Math.max(320, el.clientWidth || 800), H = o.height || 120, L = 40, R = 8, T = 6, B = 20;
  const mx = niceMax(Math.max(1, ...o.buckets.map(b => b.error + b.warn + b.info)));
  const xs = t => L + (t - o.x0) / ((o.x1 - o.x0) || 1) * (W - L - R), bw = Math.max(1.5, (W - L - R) * o.size / ((o.x1 - o.x0) || 1) - 1.5);
  const ys = v => (H - B) - v / mx * (H - T - B);
  let g = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"><g class="grid">`;
  for (let i = 0; i <= 2; i++) { const v = mx * i / 2, y = ys(v); g += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 5}" y="${y + 3}" text-anchor="end">${v | 0}</text>`; }
  for (const k of axisTicks(o.x0, o.x1, 9, hms)) g += `<text x="${xs(k.t)}" y="${H - 5}" text-anchor="middle">${esc(k.l)}</text>`;
  g += `</g>`;
  o.buckets.forEach((b, i) => { const x = xs(b.t); let y0 = ys(0);
    for (const [k, c] of [['info', '#3b82f6'], ['warn', '#f59e0b'], ['error', '#ef4444']]) { if (!b[k]) continue; const y1 = ys(b[k] + (H - B - y0) / (H - T - B) * mx);
      g += `<rect data-i="${i}" x="${x}" y="${y1}" width="${bw}" height="${Math.max(.5, y0 - y1)}" fill="${c}" opacity=".85"/>`; y0 = y1; } });
  g += `</svg>`; el.innerHTML = g;
  const svg = el.firstChild;
  svg.addEventListener('mousemove', e => { const i = e.target.dataset?.i; if (i == null) { hideTip(); return; } const b = o.buckets[i];
    showTip(e, `<b>${hms(b.t)} – ${hms(b.t + o.size)}</b><div><span class="bad">error</span> ${b.error} · <span class="warn">warn</span> ${b.warn} · <span style="color:#93c5fd">info</span> ${b.info}</div><div class="dim">click to zoom</div>`); });
  svg.addEventListener('mouseleave', hideTip);
  svg.addEventListener('click', e => { const i = e.target.dataset?.i; if (i != null && o.onPick) o.onPick(o.buckets[i].t, o.buckets[i].t + o.size); });
}

// ---------------------------------------------------------------- the loop stepper
function loopSteps(b) {
  const st = [], esc_ = b.escalated;
  const add = (n, t, d, s) => st.push({ n, t, d, s });
  const noAlert = b.status === 'done' && b.t_alert == null;
  add('L1', 'Detect', b.t_alert != null ? `alert at ${sec(b.t_alert)}<br><span class="dim">3 bad SLI rounds in a row</span>` : (noAlert ? 'no alert: the SLI never failed 3 rounds in a row' : 'watching the SLI'), b.t_alert != null ? 'done' : (noAlert ? 'skip' : 'now'));
  add('L2', 'Snapshot', b.symptom ? `symptom <span class="mono">${esc(b.symptom)}</span>` : (b.t_alert != null ? 'collecting evidence' : ''), b.symptom ? 'done' : (b.t_alert != null ? 'now' : ''));
  add('L3', 'LLM diagnosis', b.t_proposal != null ? `${esc(b.component || 'no valid answer')}<br><span class="dim">answer at ${sec(b.t_proposal)}${b.llm_seconds != null ? ` (${sec(b.llm_seconds)})` : ''}</span>` : (b.symptom ? 'qwen2.5:7b reading the evidence…' : ''), b.t_proposal != null ? 'done' : (b.symptom ? 'now' : ''));
  const gPass = b.guard === 'passed';
  add('L4', 'Guard', b.guard ? (gPass ? 'passed: on the menu and in the evidence' : esc(b.guard)) : '', b.guard ? (gPass ? 'done' : 'esc') : '');
  add('L5', 'Timing gate', b.t_proposal != null && gPass ? (b.gate_wait_s == null ? 'never act for this symptom' : `act at ${b.gate_wait_s} s if still failing`) : '', b.t_proposal != null && gPass ? 'done' : (b.guard && !gPass ? 'skip' : ''));
  let l6 = '', s6 = '';
  if (b.action) { l6 = `<span class="mono">${esc(b.action.replace(' -n sn', ''))}</span><br><span class="dim">at ${sec(b.t_action)}</span>`; s6 = 'done'; }
  else if (b.no_action) { l6 = 'not needed: SLI was back up (D1)'; s6 = 'done'; }
  else if (b.gate_never) { l6 = 'no action (gate)'; s6 = 'skip'; }
  else if (b.guard && !gPass) { l6 = 'no action (escalated)'; s6 = 'skip'; }
  else if (b.gate_wait_s != null && b.status === 'running') { l6 = `waiting until ${sec(b.planned_s)}`; s6 = 'now'; }
  else if (b.status === 'done' && gPass) { l6 = 'no action'; s6 = 'skip'; }
  add('L6', 'Act', l6, s6);
  let l7 = '', s7 = '';
  if (b.verified === true) { l7 = 'SLI up at the deadline'; s7 = 'done'; }
  else if (b.verified === false) { l7 = 'not recovered: escalated to on-call'; s7 = 'esc'; }
  else if (b.status === 'running' && b.t_alert != null) { l7 = 'deadline 240 s'; }
  add('L7', 'Verify', l7, s7);
  add('L8', 'Learn', 'not run: stored for a later refit', 'skip');
  return `<div class="steps">${st.map(x => `<div class="step ${x.s}"><div class="n">${x.n}</div><div class="t">${x.t}</div><div class="d">${x.d || '<span class="dim">–</span>'}</div></div>`).join('')}</div>`;
}
function stageBadge(b) {
  const c = b.stage?.code, l = esc(b.stage?.label || '');
  if (c === 'done') return `<span class="badge ${/escalated|invalid/.test(l) ? 'b-bad' : /no alert/.test(l) ? 'b-mute' : 'b-ok'}">${l}</span>`;
  return `<span class="badge b-warn">${esc(c)} · ${l}</span>`;
}
const yesNo = (v, good = true) => v == null ? '<span class="dim">–</span>' : (v === good ? '<span class="badge b-ok">yes</span>' : '<span class="badge b-bad">no</span>');

// ---------------------------------------------------------------- shell
const TITLES = { overview: 'Overview', incidents: 'Incidents', incident: 'Incident', logs: 'Logs', metrics: 'Metrics', map: 'Service map', pipeline: 'Pipeline & gate', about: 'About & limits' };
function shell() {
  const st = S.status; if (!st) return;
  const m = st.meta || {}, live = st.mode === 'live';
  const mc = $('#modeChip'); mc.className = 'mode-chip ' + (live ? 'live' : 'rec');
  mc.innerHTML = `<span class="dot"></span>${live ? 'LIVE' : 'RECORDED'} · ns ${esc(m.namespace || 'sn')}`;
  const rb = $('#recBanner');
  if (!live) { rb.hidden = false; rb.innerHTML = `RECORDED RUN — ${esc(m.source || '')}. Not live: this is what the console stored while the run happened` + (m.started ? `, ${esc(dateStr(+m.started))}` : '') + '.'; }
  else rb.hidden = true;
  const c = st.current, cc = $('#curChip');
  if (c) { cc.hidden = false; cc.innerHTML = `● ${esc(c.id)} · ${esc(c.stage.code)} · ${esc(c.stage.label)}`; cc.onclick = () => location.hash = '#/incidents/' + c.id; } else cc.hidden = true;
  $('#navInc').textContent = c ? '1' : '';
  const sc = m.showcase || {};
  $('#sideFoot').innerHTML = `<div><b>${esc(m.source || '')}</b></div><div>DeathStarBench Social Network</div><div>LLM qwen2.5:7b · gate ${esc((st.gate?.sha256 || sc.gate_sha256 || '').slice(0, 12))}…</div><div>times in ${esc(tzName)}</div>`;
}
function tick() { $('#clock').textContent = `${dateStr(S.now)} ${hms(S.now)}`; }

async function refreshStatus() { try { S.status = await api('/api/status'); S.now = S.status.now; shell(); } catch (e) {} }

function route() {
  const h = location.hash.replace(/^#\/?/, '') || 'overview';
  const [p, a] = h.split('/');
  S.page = p === 'incidents' && a ? 'incident' : (TITLES[p] ? p : 'overview'); S.arg = a ? decodeURIComponent(a) : null;
  $$('#nav a').forEach(x => x.classList.toggle('on', x.dataset.page === (S.page === 'incident' ? 'incidents' : S.page)));
  $('#pageTitle').textContent = S.page === 'incident' ? `Incident ${S.arg}` : TITLES[S.page];
  $('#crumb').textContent = { overview: 'Service level, incidents and ORION activity', incidents: 'Every incident ORION handled', incident: 'ORION loop L1–L8, evidence and outcome', logs: 'Search every log line of every pod', metrics: 'SLI, host and error rates over time', map: 'Call graph from the DeathStarBench source, coloured by health', pipeline: 'What each stage does, and the frozen timing gate', about: 'What this console is, and what it is not' }[S.page];
  closeDrawer(); render(true);
}
async function render(full) {
  if (S.busy) return; S.busy = true;
  try { await PAGES[S.page](full); } catch (e) { $('#view').innerHTML = `<div class="card"><div class="bad">Could not load: ${esc(e.message)}</div></div>`; }
  finally { S.busy = false; }
}

// ---------------------------------------------------------------- pages
const PAGES = {};

PAGES.overview = async () => {
  const [o, mt] = await Promise.all([api('/api/overview'), api('/api/metrics?from=0')]);
  const k = o.kpi, sli = o.sli, last = sli.last;
  const codes = last ? JSON.parse(last.codes) : [];
  const kpis = [
    ['SLI now', last ? (last.ok ? '<span class="ok">UP</span>' : '<span class="bad">DOWN</span>') : '–', last ? `codes ${esc(codes.join(' '))} · ${ago(last.ts)}` : 'no probe yet'],
    ['SLI availability', pct(sli.avail_all), `${sli.rounds_all || 0} rounds in the run · 15 min ${pct(sli.avail_15m)}`],
    ['Incidents', `${k.incidents}`, k.running ? `<span class="warn">${k.running} running now</span>` : 'none running'],
    ['Recovered by 240 s', `${k.resolved_by_deadline}`, `the studies' rule, all 3 paths${k.no_alert ? ` · ${k.no_alert} without an alert` : ''}`],
    ['Automatic restarts', `${k.auto_actions}`, `${k.right_action} right · ${k.wrong_action} wrong service`],
    ['Escalated', `${k.escalated}`, 'handed to the on-call human'],
    ['Median detect', sec(k.median_detect_s), 'injection → alert'],
    ['Median LLM', sec(k.median_llm_s), 'alert → diagnosis'],
  ];
  const cur = o.incidents.find(i => i.status === 'running');
  const lastP = mt.probes.length ? mt.probes[mt.probes.length - 1][0] : S.now;
  const x0 = mt.probes.length ? mt.probes[0][0] - 30 : S.now - 3600, x1 = cur ? Math.max(S.now, lastP) : lastP + 60;   // after the run: no empty tail
  const kinds = [['gateway', 'Gateway'], ['service', 'Services'], ['store', 'Data stores']];
  $('#view').innerHTML = `
    <div class="kpis">${kpis.map(([l, v, s]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join('')}</div>
    ${cur ? `<div class="card" style="margin-bottom:14px;border-color:#7f1d1d"><h3><span class="bad">●</span> Active incident ${esc(cur.id)} <span class="badge b-violet" title="Known to the test harness only; ORION never sees it">injected: ${FAULT_LABEL(cur.fault)}</span><span class="r"><a href="#/incidents/${esc(cur.id)}">open the full trace →</a></span></h3>${loopSteps(cur)}</div>` : ''}
    <div class="card" style="margin-bottom:14px"><h3>Service level — ORION's SLI probe <span class="r hint">3 API paths every 2 s · green OK · red failed · shaded: injected fault</span></h3><div id="ovStrip"></div></div>
    <div class="grid g21" style="margin-bottom:14px">
      <div class="card"><h3>Component health <span class="r hint">pods ready · restarts · error lines/min · <span class="sig">signal</span> = error-rate anomaly (console heuristic)</span></h3>
        ${kinds.map(([kd, lab]) => `<div class="hint" style="margin:8px 0 6px">${lab}</div><div class="svc-grid">${o.services.filter(s => s.kind === kd).map(s => {
          const down = s.pods && s.ready < s.pods || s.endpoints === 0, an = s.anomaly >= 3;
          return `<div class="svc ${down ? 'down' : an ? 'anom' : ''}" data-svc="${esc(s.name)}"><div class="nm" title="${esc(s.name)}">${esc(s.name)}</div><div class="mt">${s.pods ? `${s.ready}/${s.pods} ready` : 'no pod data'} · ${s.restarts} rst · ${s.err_per_min}/min${an ? ` · <span class="warn">z ${s.anomaly}</span>` : ''}</div>${s.reasons.length ? `<div class="mt bad">${esc(s.reasons.join(', '))}</div>` : ''}</div>`; }).join('')}</div>`).join('')}
      </div>
      <div class="card"><h3>ORION activity</h3><div class="feed">${o.feed.length ? o.feed.map(feedItem).join('') : '<div class="empty">No ORION activity yet</div>'}</div></div>
    </div>
    <div class="grid g2">
      <div class="card"><h3>Incidents</h3>${incTable(o.incidents, true)}</div>
      <div class="card"><h3>Kubernetes warning events</h3><div class="feed">${o.warnings.length ? o.warnings.map(w => `<div class="it"><div class="tm">${hms(w.ts)}</div><div><span class="badge b-warn">${esc(w.reason)}</span> <span class="mono">${esc(w.kind)}/${esc(w.name)}</span><div class="dim">${esc(w.message)}</div></div></div>`).join('') : '<div class="empty">No warnings</div>'}</div></div>
    </div>`;
  const lanes = ['home-timeline read', 'user-timeline read', 'compose post'].map((n, i) => ({ name: n, pts: mt.probes.map(p => [p[0], p[2][i] === '200', `code ${p[2][i]}`]) }));
  stripChart($('#ovStrip'), { x0, x1, lanes, bands: mt.incidents.map(b => ({ t0: b.t0, t1: b.t1, label: b.run })), xFmt: x1 - x0 < 900 ? hms : hm, tipX: hms });
  $$('.svc').forEach(x => x.onclick = () => openService(x.dataset.svc));
  $$('tr[data-inc]').forEach(x => x.onclick = () => location.hash = '#/incidents/' + x.dataset.inc);
};

function feedItem(f) {
  const d = f.data || {}, e = d.event, inc = f.incident;
  const M = { inject: ['b-violet', 'fault injected (harness)'], alert: ['b-bad', 'L1 alert: 3 bad SLI rounds'], proposal_requested: ['b-info', `L2→L3 evidence to the LLM · symptom ${d.symptom}`],
    planned: ['b-info', `L4 guard passed · L5 act at ${d.at} s: restart ${d.deployment}`], gate_never: ['b-mute', 'L5 gate: never act for this symptom'],
    action: ['b-ok', `L6 ${(d.cmd || []).slice(0, 3).join(' ')}`], no_action: ['b-ok', 'L6 no action: SLI already up (D1)'], escalate: ['b-bad', `escalated: ${d.reason}`],
    cleanup: ['b-mute', 'fault removed, reset'], pre_reset: ['b-mute', 'pre-incident reset'] };
  const [c, l] = f.kind === 'done' ? ['b-mute', `incident closed (valid ${d.valid})`] : (M[e] || ['b-mute', e]);
  return `<div class="it"><div class="tm">${hms(f.ts)}</div><div><a href="#/incidents/${esc(inc)}" class="mono">${esc(inc || '')}</a> <span class="badge ${c}">${esc(l)}</span>${d.t != null ? ` <span class="dim">t+${sec(d.t)}</span>` : ''}</div></div>`;
}

function incTable(incs, short) {
  if (!incs.length) return '<div class="empty">No incident yet</div>';
  return `<div class="tbl-wrap"><table><thead><tr><th>Incident</th><th>Injected fault <span title="harness ground truth, hidden from ORION">ⓘ</span></th><th>Status</th><th>Detect</th>${short ? '' : '<th>Symptom</th>'}<th>LLM proposal</th>${short ? '' : '<th>Guard</th><th>Gate</th>'}<th>Action</th><th>Recovered by 240 s</th><th>Right service?</th></tr></thead><tbody>${
    incs.map(i => `<tr class="click" data-inc="${esc(i.id)}"><td class="mono">${esc(i.id)}</td><td><b>${esc(i.run)}</b> <span class="dim">${FAULT_LABEL(i.fault)}</span></td><td>${stageBadge(i)}</td><td>${sec(i.t_alert)}</td>${short ? '' : `<td class="mono">${esc(i.symptom || '–')}</td>`}<td class="mono">${esc((i.proposed || '–').replace('restart deployment/', 'restart '))}</td>${short ? '' : `<td>${esc(i.guard || '–')}</td><td>${i.t_proposal == null ? '–' : (i.gate_wait_s == null ? 'never' : i.gate_wait_s + ' s')}</td>`}<td>${i.action ? `restart at ${sec(i.t_action)}` : (i.no_action ? 'none (D1)' : (i.status === 'done' ? 'none' : '…'))}</td><td>${i.recovered_by ? yesNo(i.recovered_by['240']) : '–'}</td><td>${i.correct_action == null ? '<span class="dim">no restart</span>' : yesNo(i.correct_action)}</td></tr>`).join('')}</tbody></table></div>`;
}

PAGES.incidents = async () => {
  const incs = await api('/api/incidents');
  $('#view').innerHTML = `<div class="card"><h3>Incidents <span class="r hint">Click a row for the full trace. "Injected fault" is the test harness's ground truth; ORION never sees it.</span></h3>${incTable(incs, false)}</div>`;
  $$('tr[data-inc]').forEach(x => x.onclick = () => location.hash = '#/incidents/' + x.dataset.inc);
};

PAGES.incident = async () => {
  const d = await api('/api/incidents/' + encodeURIComponent(S.arg));
  const b = d.brief, lp = d.loop, pr = d.proposer || {}, rec = d.record || {}, t0 = b.t0_wall || b.started;
  const p2 = (rec.summary || {}).p2 || {};
  const H = d.deadline_s || 240, tEnd = Math.max(H + 60, d.probes.length ? d.probes[d.probes.length - 1].t + 2 : 0, 120);
  const marks = [{ t: 0, label: 'fault injected', color: '#a78bfa' }];
  if (b.t_alert != null) marks.push({ t: b.t_alert, label: `L1 alert ${sec(b.t_alert)}`, color: '#ef4444' });
  if (lp.t_snapshot != null) marks.push({ t: lp.t_snapshot, label: 'L2 snapshot', color: '#f472b6' });
  if (b.t_proposal != null) marks.push({ t: b.t_proposal, label: `L3 LLM answer ${sec(b.t_proposal)}`, color: '#38bdf8' });
  if (b.planned_s != null) marks.push({ t: b.planned_s, label: 'L5 planned', color: '#818cf8', dash: '2 3' });
  if (b.t_action != null) marks.push({ t: b.t_action, label: `L6 restart ${sec(b.t_action)}`, color: '#22c55e' });
  marks.push({ t: H, label: `L7 deadline ${H} s`, color: '#f59e0b', dash: '6 3' });
  if (b.fault_duration_s) marks.push({ t: b.fault_duration_s, label: `fault ends ${b.fault_duration_s} s (harness)`, color: '#a78bfa', dash: '2 2' });
  if (p2.recovery_start_s != null) marks.push({ t: p2.recovery_start_s, label: `recovery starts ${sec(p2.recovery_start_s)}`, color: '#4ade80', dash: '1 2' });
  const gateRow = d.gate_row;
  const rca = d.rca;
  $('#view').innerHTML = `
    <div class="flex" style="margin-bottom:12px;flex-wrap:wrap">${stageBadge(b)} <span class="badge b-violet" title="Known to the test harness only; ORION never sees it">injected: ${esc(b.run)} · ${FAULT_LABEL(b.fault)} · ${b.fault_duration_s} s</span>
      <span class="dim">started ${hms(t0)} · times below are seconds after the injection</span><span class="sp"></span><a href="#/logs" id="incLogs">logs of this window →</a></div>
    ${loopSteps(b)}
    <div class="card" style="margin-bottom:14px"><h3>Timeline <span class="r hint">ORION's SLI probe per API path · hover for codes and markers</span></h3><div id="incStrip"></div>
      <div class="legend">${marks.map(m => `<span><i style="background:${m.color}"></i>${esc(m.label)}</span>`).join('')}</div></div>
    <div class="grid g2" style="margin-bottom:14px">
      <div class="card"><h3>L2 · Evidence ORION read <span class="r hint">${lp.view_chars || 0} characters · the exact text sent to the LLM</span></h3>
        ${lp.view ? `<div class="pre-box"><pre>${esc(lp.view)}</pre></div>` : '<div class="empty">No snapshot yet</div>'}
        ${lp.evidence ? `<div class="hint" style="margin-top:8px">Components the evidence shows (the L4 guard checks the proposal against this set): <span class="mono">${esc(lp.evidence.join(', '))}</span></div>` : ''}</div>
      <div class="card"><h3>L3 · LLM diagnosis <span class="r hint">qwen2.5:7b, temperature 0, fixed seed</span></h3>
        ${pr.proposal ? `<div class="kv"><div>Faulty component</div><div><b>${esc(pr.proposal.component)}</b></div><div>Action chosen</div><div class="mono">${esc(pr.proposal.action)}</div><div>Reason given</div><div>${esc(pr.proposal.reason)}</div><div>Answer time</div><div>${sec(pr.seconds)} after the request · ${pr.prompt_tokens ?? '–'} prompt tokens · ${pr.output_tokens ?? '–'} output tokens</div><div>Valid JSON on the menu</div><div>${yesNo(pr.valid)}</div></div>
          <details style="margin-top:8px"><summary class="hint">raw answer</summary><div class="pre-box"><pre>${esc(pr.response)}</pre></div></details>` : (pr.error ? `<div class="bad">${esc(pr.error)}</div>` : '<div class="empty">Waiting for the LLM</div>')}
        <h3 style="margin-top:16px">L4 · Guard</h3><div>${b.guard ? (b.guard === 'passed' ? '<span class="badge b-ok">passed</span> the action is on the menu (restart of a stateless deployment) and its deployment appears in the evidence' : `<span class="badge b-bad">${esc(b.guard)}</span> → escalated`) : '<span class="dim">–</span>'}</div></div>
    </div>
    <div class="grid g3" style="margin-bottom:14px">
      <div class="card"><h3>L5 · Timing gate</h3>${gateRow ? `<table class="gate-tbl"><thead><tr><th>symptom</th><th>H 135 s</th><th>H 240 s</th><th>H 480 s</th></tr></thead><tbody><tr><td class="mono">${esc(lp.symptom)}</td>${['135', '240', '480'].map(h => `<td class="${h === String(H) ? 'hl' : ''}">${gateRow[h] == null ? 'never' : gateRow[h] + ' s'}</td>`).join('')}</tr></tbody></table>
        <div class="hint" style="margin-top:8px">The gate was fitted on Study 2 (600 episodes) and frozen before this run. At the ${H} s deadline it says: ${b.gate_wait_s == null ? '<b>never act</b> for this symptom' : `<b>act at ${b.gate_wait_s} s</b> if the SLI is still failing`}.</div>` : (lp.symptom ? `<div>symptom <span class="mono">${esc(lp.symptom)}</span> is not in the gate: ${b.gate_wait_s} s</div>` : '<div class="empty">–</div>')}</div>
      <div class="card"><h3>L6–L7 · Act and verify</h3><div class="kv">
        <div>Planned</div><div>${b.planned_s != null ? sec(b.planned_s) : '–'}</div>
        <div>Action</div><div>${b.action ? `<span class="mono">${esc(b.action)}</span> at ${sec(b.t_action)}` : (b.no_action ? 'none: the SLI was back up at the planned time (D1 rule)' : (b.gate_never ? 'none (gate: never)' : '–'))}</div>
        <div>SLI up at ${H} s</div><div>${yesNo(b.verified)}</div>
        <div>Escalation</div><div>${b.escalated ? `<span class="badge b-bad">${esc(b.escalated.by)}</span> at ${sec(b.escalated.t)}: ${esc(b.escalated.reason)}` : 'none'}</div></div></div>
      <div class="card"><h3>Outcome <span class="r hint">the studies' rule, all 3 paths</span></h3>${p2.recovered_by ? `<div class="kv">
        <div>Recovery started</div><div>${sec(p2.recovery_start_s)}</div>
        <div>Recovered by 135 / 240 / 480 s</div><div>${yesNo(p2.recovered_by['135'])} ${yesNo(p2.recovered_by['240'])} ${yesNo(p2.recovered_by['480'])}</div>
        <div>Restarts</div><div>${rec.action_taken ? 1 : 0}</div>
        <div>Right service restarted</div><div>${rec.correct_action == null ? '<span class="dim">no restart</span>' : yesNo(rec.correct_action)} <span class="dim">(runbook for ${esc(b.run)}: ${esc(b.fault.runbook || '')})</span></div>
        <div>Valid incident</div><div>${yesNo(rec.valid)}</div></div>` : '<div class="empty">After the incident closes</div>'}</div>
    </div>
    <div class="card" style="margin-bottom:14px;border-color:#4c1d95"><h3><span class="sig">supporting signals</span> Console analysis — not part of ORION's decision <span class="r hint">${rca ? `window ${hms(rca.window[0])}–${hms(rca.window[1])} (the minute before the alert, to the snapshot)` : ''}</span></h3>
      <div class="note">${esc(rca?.note || d.patterns_note)}</div>
      <div class="grid g2"><div><div class="hint" style="margin-bottom:6px">Evidence ranking of likely root causes</div>${rca && rca.ranking.length ? `<table><thead><tr><th>#</th><th>component</th><th>score</th><th>signals</th></tr></thead><tbody>${rca.ranking.map((r, i) => `<tr><td>${i + 1}</td><td><b>${esc(r.component)}</b>${pr.proposal && pr.proposal.component === r.component ? ' <span class="badge b-info">= LLM</span>' : ''}</td><td>${r.score}</td><td>${r.signals.map(s => `<div class="dim">• ${esc(s)}</div>`).join('')}</td></tr>`).join('')}</tbody></table>` : '<div class="empty">No component shows a hard signal or an error-rate anomaly in this window</div>'}</div>
      <div><div class="hint" style="margin-bottom:6px">Error log patterns in the incident window</div>${d.patterns.length ? `<div class="tbl-wrap" style="max-height:300px"><table><thead><tr><th>pattern</th><th>service</th><th>lines</th><th>first</th></tr></thead><tbody>${d.patterns.map(p => `<tr><td class="msg">${p.new ? '<span class="badge b-warn">new</span> ' : ''}${esc(p.template)}</td><td>${esc(p.service)}</td><td>${p.n}</td><td style="white-space:nowrap">${t0 ? rel(p.first - t0) : hms(p.first)}</td></tr>`).join('')}</tbody></table></div>` : '<div class="empty">No error lines in the window</div>'}</div></div></div>
    <div class="grid g2">
      <div class="card"><h3>Error log lines <span class="r hint">${d.error_logs.length}${d.error_logs.length >= 400 ? '+ (first 400)' : ''}</span></h3><div class="tbl-wrap" style="max-height:380px"><table><tbody>${d.error_logs.map(l => `<tr><td class="mono dim" style="white-space:nowrap">${rel(l.ts - t0)}</td><td>${esc(l.service)}</td><td class="msg">${esc(l.msg)}</td></tr>`).join('') || '<tr><td class="empty">none</td></tr>'}</tbody></table></div></div>
      <div class="card"><h3>Kubernetes events</h3><div class="tbl-wrap" style="max-height:380px"><table><tbody>${d.k8s_events.map(e => `<tr><td class="mono dim" style="white-space:nowrap">${rel(e.ts - t0)}</td><td><span class="badge ${e.type === 'Warning' ? 'b-warn' : 'b-mute'}">${esc(e.reason)}</span></td><td><span class="mono">${esc(e.kind)}/${esc(e.name)}</span><div class="dim">${esc(e.message)}</div></td></tr>`).join('') || '<tr><td class="empty">none</td></tr>'}</tbody></table></div></div>
    </div>`;
  const names = ['home-timeline read', 'user-timeline read', 'compose post'];
  stripChart($('#incStrip'), { x0: -10, x1: tEnd, lanes: names.map((n, i) => ({ name: n, pts: d.probes.map(p => { const c = JSON.parse(p.codes); return [p.t, c[i] === '200', `code ${c[i]}`]; }) })),
    marks, xFmt: t => `${t | 0}s`, tipX: t => `t+${t.toFixed(1)} s (${hms(t0 + t)})` });
  $('#incLogs').onclick = ev => { ev.preventDefault(); Object.assign(S.logs, { range: 'custom', from: t0 - 30, to: t0 + tEnd, q: '', errorsOnly: true, tail: false }); location.hash = '#/logs'; };
};

PAGES.logs = async (full) => {
  const L = S.logs;
  if (full || !$('#lq')) {
    $('#view').innerHTML = `
      <div class="qbar"><input type="text" id="lq" spellcheck="false" placeholder='service:nginx-thrift level:error "connection refused"   (fields: service pod container level src; !value negates; * wildcard)' value="${esc(L.q)}">
        <select id="lr"><option value="300">Last 5 min</option><option value="900">Last 15 min</option><option value="3600">Last 1 h</option><option value="10800">Last 3 h</option><option value="all">Whole run</option><option value="custom">Selected window</option></select>
        <label class="tog"><input type="checkbox" id="le"> errors only</label><label class="tog" ${S.status?.mode === 'live' ? '' : 'hidden'}><input type="checkbox" id="lt"> live tail</label><button class="primary" id="lgo">Search</button></div>
      <div class="card" style="margin-bottom:12px"><div class="flex"><b id="ltot"></b><span class="dim" id="lwin"></span><span class="sp"></span><span class="legend" style="margin:0"><span><i style="background:#ef4444"></i>error</span><span><i style="background:#f59e0b"></i>warn</span><span><i style="background:#3b82f6"></i>info</span></span></div><div id="lhist"></div></div>
      <div class="grid g12" style="grid-template-columns:230px 1fr">
        <div class="card"><h3>Services</h3><div id="lfac"></div></div>
        <div class="card"><div class="tabs"><button data-t="lines">Log lines</button><button data-t="patterns">Patterns</button></div><div id="lbody"></div></div></div>`;
    $('#lr').value = L.range; $('#le').checked = L.errorsOnly; $('#lt').checked = L.tail;
    const go = () => { L.q = $('#lq').value; L.range = $('#lr').value; L.errorsOnly = $('#le').checked; L.open.clear(); render(false); };
    $('#lgo').onclick = go; $('#lq').onkeydown = e => { if (e.key === 'Enter') go(); };
    $('#lr').onchange = go; $('#le').onchange = go; $('#lt').onchange = () => { L.tail = $('#lt').checked; };
    $$('.tabs button').forEach(b => b.onclick = () => { L.tab = b.dataset.t; render(false); });
  }
  $$('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.t === L.tab));
  let from, to;
  if (L.range === 'custom' && L.from != null) { from = L.from; to = L.to; }
  else if (L.range === 'all') { from = 0; to = S.now + 5; }
  else { to = S.now + 5; from = to - (+L.range || 900); }
  const qs = `q=${encodeURIComponent(L.q)}&from=${from}&to=${to}&errors_only=${L.errorsOnly}`;
  const [res, hist] = await Promise.all([api(`/api/logs?${qs}&limit=300`), api(`/api/logs/histogram?${qs}&buckets=90`)]);
  $('#ltot').textContent = `${res.total.toLocaleString()} log lines`;
  $('#lwin').textContent = ` · ${dateStr(res.from > 1e9 ? res.from : res.to)} ${hms(res.from > 1e9 ? res.from : (hist.buckets[0]?.t ?? res.from))} – ${hms(res.to)}`;
  const hx0 = from > 1e9 ? from : (hist.buckets[0]?.t ?? to - 900);
  barChart($('#lhist'), { x0: hx0, x1: to, size: hist.size, buckets: hist.buckets, onPick: (a, z) => { Object.assign(L, { range: 'custom', from: a, to: z, tail: false }); $('#lr').value = 'custom'; $('#lt').checked = false; render(false); } });
  $('#lfac').innerHTML = res.facets.map(f => `<div class="facet" data-s="${esc(f.service)}"><span>${esc(f.service)}</span><span class="dim">${f.n}${f.e ? ` · <span class="bad">${f.e}</span>` : ''}</span></div>`).join('') || '<div class="dim">–</div>';
  $$('#lfac .facet').forEach(x => x.onclick = () => { const s = `service:${x.dataset.s}`; L.q = L.q.includes(s) ? L.q.replace(s, '').trim() : (s + ' ' + L.q.replace(/service:\S+/g, '')).trim(); $('#lq').value = L.q; render(false); });
  if (L.tab === 'patterns') {
    const p = await api(`/api/logs/patterns?from=${from}&to=${to}&errors_only=${L.errorsOnly}`);
    $('#lbody').innerHTML = `<div class="hint" style="margin-bottom:6px">Lines grouped by pattern: times, ids, addresses and numbers masked.</div><div class="tbl-wrap"><table><thead><tr><th>lines</th><th>service</th><th>pattern</th><th>first</th><th>last</th></tr></thead><tbody>${p.rows.map(r => `<tr><td>${r.n}</td><td>${esc(r.service)}</td><td class="msg">${r.e ? '<span class="lv lv-error">err</span> ' : ''}${esc(r.template)}</td><td class="mono dim">${hms(r.first)}</td><td class="mono dim">${hms(r.last)}</td></tr>`).join('')}</tbody></table></div>`;
    return;
  }
  $('#lbody').innerHTML = res.rows.length ? `<div class="tbl-wrap" style="max-height:620px"><table><thead><tr><th>time</th><th>service</th><th>level</th><th>message</th></tr></thead><tbody>${res.rows.map(r => `<tr class="click" data-id="${r.id}"><td class="mono dim" style="white-space:nowrap">${hms(r.ts)}<span style="opacity:.6">.${String(Math.floor((r.ts % 1) * 1000)).padStart(3, '0')}</span></td><td style="white-space:nowrap">${esc(r.service)}</td><td><span class="lv lv-${r.level}">${r.level}</span></td><td class="msg">${esc(r.msg.length > 400 && !L.open.has(r.id) ? r.msg.slice(0, 400) + ' …' : r.msg)}</td></tr>${L.open.has(r.id) ? `<tr class="exp"><td></td><td colspan="3"><div class="kv"><div>pod</div><div class="mono">${esc(r.pod)}</div><div>container</div><div class="mono">${esc(r.container)}</div><div>pattern key</div><div class="mono">${esc(r.tkey)}</div><div>source</div><div>${esc(r.src)}${r.src === 'stream' ? ' (kubectl logs stream, kubelet timestamp)' : r.src.startsWith('snapshot') ? ' (the tail ORION read at the alert)' : ' (end-of-run tail; time from the line itself)'}</div><div>error-ish (ORION's rule)</div><div>${r.errorish ? 'yes' : 'no'}</div></div></td></tr>` : ''}`).join('')}</tbody></table></div>${res.total > res.rows.length ? `<div class="hint" style="margin-top:6px">Showing the newest ${res.rows.length} of ${res.total.toLocaleString()}. Narrow the query or the window to see older lines.</div>` : ''}` : '<div class="empty">No log line matches</div>';
  $$('#lbody tr[data-id]').forEach(x => x.onclick = () => { const id = +x.dataset.id; L.open.has(id) ? L.open.delete(id) : L.open.add(id); render(false); });
};

PAGES.metrics = async (full) => {
  const M = S.metrics;
  const from = M.range === 'run' ? 0 : S.now - +M.range;
  const m = await api(`/api/metrics?from=${from}&to=${S.now + 5}`);
  const x0 = m.probes.length ? (M.range === 'run' ? m.probes[0][0] - 30 : from) : (from || S.now - 3600), x1 = S.now;
  const bands = m.incidents.map(b => ({ t0: b.t0, t1: b.t1, label: b.id }));
  const colors = ['#38bdf8', '#a78bfa', '#f472b6', '#22c55e', '#f59e0b', '#ef4444', '#2dd4bf', '#e879f9'];
  const names = ['home-timeline read', 'user-timeline read', 'compose post'];
  const bucket = (pts, w, f) => { const o = new Map(); for (const p of pts) { const k = Math.floor(p[0] / w) * w; if (!o.has(k)) o.set(k, []); o.get(k).push(p); } return [...o.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => [k + w / 2, f(v)]); };
  const w = Math.max(30, (x1 - x0) / 120), xFmt = x1 - x0 < 900 ? hms : hm;
  $('#view').innerHTML = `
    <div class="flex" style="margin-bottom:12px"><select id="mr"><option value="900">Last 15 min</option><option value="3600">Last 1 h</option><option value="run">Whole run</option></select><span class="hint">Shaded: an injected fault (harness). Charts refresh on new data.</span></div>
    <div class="grid g2">
      <div class="card"><h3>SLI success per API path <span class="r hint">% of probe rounds OK, ${Math.round(w)} s buckets</span></h3><div id="m1"></div><div class="legend">${names.map((n, i) => `<span><i style="background:${colors[i]}"></i>${n}</span>`).join('')}</div></div>
      <div class="card"><h3>Probe rounds <span class="r hint">every round of ORION's SLI probe</span></h3><div id="m2"></div></div>
      <div class="card"><h3>Error log lines per component <span class="r hint">lines per ${Math.round(m.err_bucket_s)} s, top 8</span></h3><div id="m3"></div><div class="legend">${Object.keys(m.errors).map((s, i) => `<span><i style="background:${colors[i % 8]}"></i>${esc(s)}</span>`).join('') || '<span>none</span>'}</div></div>
      <div class="card"><h3>Pods not ready</h3><div id="m4"></div></div>
      <div class="card"><h3>Machine CPU and load <span class="r hint">the whole machine: cluster, LLM and probe</span></h3><div id="m5"></div><div class="legend"><span><i style="background:#38bdf8"></i>CPU %</span><span><i style="background:#f59e0b"></i>load 1 min × 25</span></div></div>
      <div class="card"><h3>Machine memory available <span class="r hint">MB</span></h3><div id="m6"></div></div>
    </div>`;
  $('#mr').value = M.range; $('#mr').onchange = () => { M.range = $('#mr').value; render(true); };
  lineChart($('#m1'), { x0, x1, xFmt, yMax: 100, yFmt: v => (+v).toFixed(0) + '%', bands, tipX: hms, series: names.map((n, i) => ({ name: n, color: colors[i], pts: bucket(m.probes, w, v => 100 * v.filter(p => p[2][i] === '200').length / v.length) })) });
  stripChart($('#m2'), { x0, x1, xFmt, tipX: hms, bands: bands.map(b => ({ ...b, label: '' })), lanes: names.map((n, i) => ({ name: n, pts: m.probes.map(p => [p[0], p[2][i] === '200', `code ${p[2][i]}`]) })) });
  lineChart($('#m3'), { x0, x1, xFmt, bands, tipX: hms, yFmt: v => Number.isInteger(+v) ? String(v) : (+v).toFixed(1), series: Object.entries(m.errors).map(([s, pts], i) => ({ name: s, color: colors[i % 8], pts: pts.map(p => [+p[0], p[1]]) })) });
  lineChart($('#m4'), { x0, x1, xFmt, bands, tipX: hms, yMax: Math.max(4, ...m.not_ready.filter(p => p[0] >= x0 && p[0] <= x1).map(p => p[1])), yFmt: v => Number.isInteger(+v) ? String(v) : (+v).toFixed(1), series: [{ name: 'pods not ready', color: '#ef4444', step: true, area: true, pts: m.not_ready }] });
  lineChart($('#m5'), { x0, x1, xFmt, yMax: 100, bands, tipX: hms, yFmt: v => (+v).toFixed(0), series: [{ name: 'CPU %', color: '#38bdf8', area: true, pts: m.host.map(h => [h[0], h[1]]) }, { name: 'load ×25', color: '#f59e0b', pts: m.host.map(h => [h[0], h[2] * 25]) }] });
  lineChart($('#m6'), { x0, x1, xFmt, bands, tipX: hms, series: [{ name: 'MB available', color: '#22c55e', area: true, pts: m.host.map(h => [h[0], h[3]]) }] });
};

const MAP_COLS = [['nginx-thrift'],
  ['compose-post-service', 'home-timeline-service', 'user-timeline-service', 'social-graph-service', 'user-service'],
  ['unique-id-service', 'media-service', 'text-service', 'url-shorten-service', 'user-mention-service', 'post-storage-service'],
  ['home-timeline-redis', 'post-storage-memcached', 'post-storage-mongodb', 'user-timeline-redis', 'user-timeline-mongodb', 'social-graph-redis', 'social-graph-mongodb', 'user-memcached', 'user-mongodb', 'url-shorten-memcached', 'url-shorten-mongodb', 'media-memcached', 'media-mongodb']];
PAGES.map = async () => {
  const incs = await api('/api/incidents');
  const at = S.mapAt || '';
  const t = await api('/api/topology' + (at ? `?at=${at}` : ''));
  const byId = Object.fromEntries(t.nodes.map(n => [n.id, n]));
  const W = 1000, nw = 190, nh = 34, colX = [20, 270, 520, 790], gap = 8;
  const pos = {}; let maxH = 0;
  MAP_COLS.forEach((col, ci) => { const ids = col.filter(x => byId[x]); const h = ids.length * (nh + gap); maxH = Math.max(maxH, h);
    ids.forEach((id, i) => pos[id] = { x: colX[ci], y: 30 + i * (nh + gap) }); });
  for (const n of t.nodes) if (!pos[n.id]) pos[n.id] = { x: colX[2], y: 30 + maxH, extra: true };
  const H = maxH + 70, col = s => s === 'down' ? '#ef4444' : s === 'anomalous' ? '#f59e0b' : '#22c55e';
  let g = `<svg class="chart" viewBox="0 0 ${W} ${H}" style="max-height:${H}px">`;
  ['Gateway', 'Called by nginx', 'Other services', 'Data stores'].forEach((l, i) => g += `<text x="${colX[i]}" y="16" style="font-weight:700;letter-spacing:.06em">${l.toUpperCase()}</text>`);
  for (const e of t.edges) { const a = pos[e.from], b = pos[e.to]; if (!a || !b) continue; const hot = byId[e.to].state !== 'ok';
    let d; if (a.x === b.x) { const x = a.x + nw, y1 = a.y + nh / 2, y2 = b.y + nh / 2; d = `M${x},${y1} C${x + 40},${y1} ${x + 40},${y2} ${x},${y2}`; }
    else { const x1 = a.x + nw, y1 = a.y + nh / 2, x2 = b.x, y2 = b.y + nh / 2, mx = (x1 + x2) / 2; d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`; }
    g += `<path d="${d}" fill="none" stroke="${hot ? col(byId[e.to].state) : '#2a3850'}" stroke-width="${hot ? 1.8 : 1}" opacity="${hot ? .9 : .8}" marker-end="url(#ar${hot ? 'h' : ''})"/>`; }
  g += `<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L8,4L0,8z" fill="#2a3850"/></marker><marker id="arh" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L8,4L0,8z" fill="#ef4444"/></marker></defs>`;
  const top = new Set((t.rca || []).slice(0, 1).map(r => r.component));
  for (const n of t.nodes) { const p = pos[n.id], c = col(n.state);
    g += `<g class="map-node" data-svc="${esc(n.id)}"><rect x="${p.x}" y="${p.y}" width="${nw}" height="${nh}" fill="${n.state === 'down' ? '#2a0f14' : '#0e1627'}" stroke="${top.has(n.id) ? '#c4b5fd' : c}" ${top.has(n.id) ? 'stroke-dasharray="4 2" stroke-width="2.4"' : ''}/>
      <circle cx="${p.x + 12}" cy="${p.y + nh / 2}" r="4" fill="${c}"/><text x="${p.x + 22}" y="${p.y + 14}">${esc(n.id)}</text>
      <text class="sub" x="${p.x + 22}" y="${p.y + 27}">${n.pods ? `${n.ready}/${n.pods} ready` : 'no pods'}${n.endpoints === 0 ? ' · no endpoint' : ''} · ${n.err_per_min}/min${n.anomaly >= 3 ? ` · z ${n.anomaly}` : ''}</text></g>`; }
  g += `</svg>`;
  const opts = [['', S.status?.mode === 'live' ? 'now' : 'end of the recording']].concat(incs.filter(i => i.t0_wall && i.t_alert != null)
    .map(i => [String(i.t0_wall + i.t_alert + 15), `${i.id} ${i.run}: 15 s after the alert`]));
  $('#view').innerHTML = `<div class="flex" style="margin-bottom:12px"><span class="hint">Show the map at</span><select id="mapAt">${opts.map(([v, l]) => `<option value="${v}" ${v === at ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select><span class="hint">${at ? hms(+at) : ''}</span></div><div class="grid g21"><div class="card"><h3>Call graph <span class="r hint"><span class="ok">●</span> ok <span class="warn">●</span> error-rate anomaly <span class="bad">●</span> pods not ready or no endpoint · dashed violet: console's top-ranked suspect</span></h3>${g}<div class="hint" style="margin-top:6px">Edges: ${esc(t.source)}. They show who can call whom, not live traffic.</div></div>
    <div class="card"><h3><span class="sig">supporting signals</span> Likely root causes <span class="r hint">the 2 min before ${at ? hms(+at) : 'now'}</span></h3><div class="note">${esc(t.rca_note)}</div>${t.rca.length ? t.rca.map((r, i) => `<div style="padding:8px 0;border-bottom:1px solid var(--line)"><div class="flex"><b>${i + 1}. ${esc(r.component)}</b><span class="sp"></span><span class="badge b-violet">score ${r.score}</span></div>${r.signals.map(s => `<div class="dim" style="font-size:12px">• ${esc(s)}</div>`).join('')}</div>`).join('') : '<div class="empty">No component shows a problem in these 2 minutes</div>'}
    ${t.current ? `<div class="note amber" style="margin-top:12px">Incident ${esc(t.current.id)} is running. ORION's own diagnosis is on its <a href="#/incidents/${esc(t.current.id)}">trace</a>.</div>` : ''}</div></div>`;
  $$('.map-node').forEach(x => x.onclick = () => openService(x.dataset.svc));
  $('#mapAt').onchange = () => { S.mapAt = $('#mapAt').value; render(true); };
};

PAGES.pipeline = async () => {
  const g = await api('/api/gate'); const sc = (S.status?.meta || {}).showcase || {};
  const steps = (sc.steps || []).filter(s => ['gate', 'ollama', 'model_loaded', 'X0'].includes(s.step));
  const stage = [
    ['L1', 'Detect', 'ORION\'s SLI probe calls 3 API paths of the application every 2 s (home-timeline read, user-timeline read, compose post). The alert fires at the 3rd failed round in a row.'],
    ['L2', 'Diagnose (snapshot)', 'At the alert, one snapshot of the cluster: objects, events, describe, the last 50 log lines of every container. It is scrubbed (no fault names, no chaos objects), only lines written after the incident began are kept, and it is cut to a compact operator\'s view.'],
    ['L3', 'Propose (LLM)', 'qwen2.5:7b through Ollama 0.40.22, on the CPU or on a GPU if the machine has one (temperature 0, fixed seed, JSON schema) names the faulty component and picks one action from a fixed menu: restart one of 12 stateless deployments, or escalate. Probing goes on while it thinks.'],
    ['L4', 'Guard', 'The action runs only if it is on the menu and its deployment appears in the evidence (not ready, restarting, no endpoints, or named in a shown log line or event). A database is never restarted: it would lose data. Otherwise: escalate.'],
    ['L5', 'Timing gate (the contribution)', 'The frozen gate gives the wait W for the symptom at the deadline H. The action is planned for max(W, the time the answer arrived). Waiting lets faults that clear by themselves clear, which saves restarts.'],
    ['L6', 'Act', 'At the planned time, only if the SLI is still failing (rule D1 of the studies): kubectl rollout restart of the chosen deployment.'],
    ['L7', 'Verify', 'At H = 240 s: if the SLI is not up, escalate to a human. No second automatic action.'],
    ['L8', 'Learn', 'Not run. Each incident is stored in the studies\' record format for a later refit of the gate.'],
  ];
  const ch = g.choice || {};
  $('#view').innerHTML = `
    <div class="grid g4" style="margin-bottom:14px">${stage.map(([n, t, d]) => `<div class="card" ${n === 'L5' ? 'style="border-color:#0369a1"' : ''}><h3><span class="mono">${n}</span> ${esc(t)}</h3><div style="color:#c5d0e0">${esc(d)}</div></div>`).join('')}</div>
    <div class="grid g2">
      <div class="card"><h3>The frozen timing gate <span class="r hint">${esc(g.path || 'gate_e2e.json')}</span></h3>
        <table class="gate-tbl"><thead><tr><th>symptom at the alert</th><th>H = 135 s</th><th>H = 240 s</th><th>H = 480 s</th></tr></thead><tbody>${Object.entries(ch).map(([s, r]) => `<tr><td class="mono">${esc(s)}</td>${['135', '240', '480'].map(h => `<td class="${h === '240' ? 'hl' : ''}">${r[h] == null ? 'never' : r[h] + ' s'}</td>`).join('')}</tr>`).join('')}<tr><td class="dim">any other symptom</td><td colspan="3" class="dim">${g.unseen_symptom_wait_s ?? 60} s</td></tr></tbody></table>
        <div class="kv" style="margin-top:12px"><div>Fitted on</div><div>${g.n_episodes} episodes, ${g.n_sessions} sessions (${esc(g.source)}: Study 2, DeathStarBench)</div><div>Method</div><div>Kaplan–Meier natural recovery against recovery after a restart; ${g.b_gate} bootstrap resamples; κ = ${g.kappa}; q = ${g.q_gate}; waits 60…420 s or never, in a fixed order</div><div>Analysis file</div><div class="mono">${esc((g.analysis_sha256 || '').slice(0, 16))}…</div><div>Deadline used here</div><div>${g.deadline_s} s (the registered primary deadline)</div></div></div>
      <div class="card"><h3>Faults the harness injects <span class="r hint">ground truth; ORION never sees it</span></h3><table><thead><tr><th>code</th><th>fault</th><th>target</th><th>runbook action</th></tr></thead><tbody>${Object.entries(g.faults).map(([k, f]) => `<tr><td><b>${k}</b></td><td>${esc(f.what)}</td><td class="mono">${esc(f.target)}</td><td class="mono">${esc(f.runbook)}</td></tr>`).join('')}</tbody></table>
        <h3 style="margin-top:16px">Start checks of this run</h3>${steps.length ? steps.map(s => `<div class="mono" style="font-size:12px;padding:3px 0">${esc(s.step)} ${esc(JSON.stringify(Object.fromEntries(Object.entries(s).filter(([k]) => !['step', 't'].includes(k)))))}</div>`).join('') : '<div class="dim">–</div>'}</div>
    </div>`;
};

PAGES.about = async () => {
  const st = S.status || {}, m = st.meta || {}, live = st.mode === 'live';
  $('#view').innerHTML = `<div class="grid g2">
    <div class="card"><h3>What this console is</h3><div style="color:#c5d0e0;line-height:1.6">
      <p>A read-only operations console for ORION, the remediation-timing loop of this PhD project. It watches the system the way an operator's tools would: ORION's SLI probe, every pod's logs, Kubernetes events, pods and endpoints, and the machine's CPU and memory. It shows ORION's loop (L1–L8) for each incident as it happens.</p>
      <p>The console takes no action and changes nothing. Every decision on screen (alert, diagnosis, guard, gate, restart, escalation) is ORION's own, made by <span class="mono">orion_pilot/e2e.py</span> unchanged. The console reads ORION's incident record while the loop runs.</p>
      <p><b>Supporting signals</b> (marked <span class="sig">signal</span>): the error-rate anomaly score, new log patterns and the root-cause ranking. They are this console's own heuristics. They were not part of Study 1 or Study 2, have not been evaluated, and do not feed ORION.</p></div></div>
    <div class="card"><h3>Limits</h3><div style="color:#c5d0e0;line-height:1.6"><ul style="padding-left:18px;margin:0">
      <li>The system is DeathStarBench Social Network on a one-node kind cluster on ${/^GitHub Actions/.test(m.source || '') ? 'a GitHub Actions runner (4 vCPU)' : 'this laptop (WSL2 and Docker Desktop)'}. It is a testbed, not a production system.</li>
      <li>The faults are injected by Chaos Mesh on a fixed schedule: five incidents, one of each Study 2 fault type. This is a showcase, not data. Its records are never part of the studies' analyses.</li>
      <li>The LLM runs locally through Ollama: on a CPU-only machine a diagnosis takes tens of seconds; with a GPU it is faster.</li>
      <li>The study results (the gate's evidence) come from the registered Studies 1 and 2, not from this console.</li>
      <li>${live ? 'This page is live. When the run ends, its store (console.db) is saved with the run, and the same console can show it again as a recording.' : 'This page shows a recording. It is not live.'}</li></ul></div></div>
    <div class="card"><h3>Data source</h3><div class="kv"><div>Mode</div><div>${live ? '<span class="ok">live</span>' : '<span class="warn">recording</span>'}</div><div>Source</div><div>${esc(m.source || '')}</div><div>Namespace</div><div class="mono">${esc(m.namespace || 'sn')}</div>${m.dsb_commit ? `<div>DeathStarBench</div><div class="mono">${esc(m.dsb_commit)}</div>` : ''}${m.variant ? `<div>Variant</div><div>${esc(m.variant)}</div>` : ''}<div>Stored</div><div>${Object.entries(st.counts || {}).map(([k, v]) => `${v.toLocaleString()} ${k}`).join(' · ')}</div></div></div>
    <div class="card"><h3>Collectors</h3>${Object.keys(st.collectors || {}).length ? `<div class="kv">${Object.entries(st.collectors).map(([k, v]) => `<div>${esc(k)}</div><div class="${/^ok/.test(v) ? 'ok' : /error|rc /.test(v) ? 'bad' : ''}">${esc(v)}</div>`).join('')}</div>` : '<div class="dim">none (recording)</div>'}<div class="hint" style="margin-top:10px">API documentation: <a href="/api/docs">/api/docs</a></div></div></div>`;
};

// ---------------------------------------------------------------- service drawer
async function openService(name) {
  const d = await api('/api/service/' + encodeURIComponent(name)), dr = $('#drawer');
  dr.hidden = false;
  dr.innerHTML = `<button class="x" id="dx">✕</button><h2 style="margin:0 0 4px">${esc(d.name)}</h2><div class="dim" style="margin-bottom:12px">${esc(d.kind)}</div>
    <div class="kv" style="margin-bottom:14px"><div>Called by</div><div>${esc(d.callers.join(', ') || '–')}</div><div>Calls</div><div>${esc(d.callees.join(', ') || '–')}</div>${d.anomaly ? `<div>Error rate <span class="sig">signal</span></div><div>${d.anomaly.now_per_min}/min, baseline ${d.anomaly.base_per_min}/min, z ${d.anomaly.score}</div>` : ''}</div>
    <h3 class="muted" style="font-size:12px;text-transform:uppercase">Pods</h3>${d.pods.map(p => `<div class="mono" style="font-size:12px">${esc(p.pod)} · ${esc(p.phase)} · ready ${p.ready ? '<span class="ok">yes</span>' : '<span class="bad">no</span>'} · restarts ${p.restarts}${p.reason ? ' · <span class="bad">' + esc(p.reason) + '</span>' : ''}</div>`).join('') || '<div class="dim">no pod data</div>'}
    <h3 class="muted" style="font-size:12px;text-transform:uppercase;margin-top:14px">Recent log lines <a href="#/logs" id="dlogs" style="float:right;text-transform:none">search →</a></h3><div class="pre-box" style="max-height:300px">${d.logs.map(l => `<pre><span class="dim">${hms(l.ts)}</span> <span class="lv lv-${l.level}">${l.level}</span> ${esc(l.msg)}</pre>`).join('') || '<div class="dim">none</div>'}</div>
    <h3 class="muted" style="font-size:12px;text-transform:uppercase;margin-top:14px">Kubernetes events</h3>${d.events.map(e => `<div style="font-size:12px;padding:3px 0"><span class="dim mono">${hms(e.ts)}</span> <span class="badge ${e.type === 'Warning' ? 'b-warn' : 'b-mute'}">${esc(e.reason)}</span> ${esc(e.message)}</div>`).join('') || '<div class="dim">none</div>'}`;
  $('#dx').onclick = closeDrawer;
  $('#dlogs').onclick = () => { Object.assign(S.logs, { q: `service:${name}`, range: 'all', tail: false }); closeDrawer(); };
}
function closeDrawer() { $('#drawer').hidden = true; }
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });

// ---------------------------------------------------------------- polling
async function poll() {
  try {
    const v = await api('/api/version'); S.now = v.now; tick();
    const key = JSON.stringify(v.v);
    if (key !== S.ver) {
      const first = S.ver == null; S.ver = key; await refreshStatus();
      if (!first && v.mode === 'live') {
        if (S.page === 'logs' && !S.logs.tail) return;
        if (S.page === 'about' || S.page === 'pipeline') return;
        if (!$('#drawer').hidden) return;
        render(false);
      }
    }
  } catch (e) {}
}
window.addEventListener('hashchange', route);
window.addEventListener('resize', () => { clearTimeout(window._rz); window._rz = setTimeout(() => render(false), 250); });
(async () => { await refreshStatus(); tick(); route(); setInterval(poll, 3000); setInterval(() => { if (S.status?.mode === 'live') { S.now += 1; tick(); } }, 1000); })();
