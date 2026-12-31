'use strict';
// No third-party script, no request to another site, nothing stored.
(() => {
const $ = i => document.getElementById(i), NS = 'http://www.w3.org/2000/svg', calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (tag, at = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(at)) k in e && k !== 'list' ? e[k] = v : e.setAttribute(k, v); e.append(...kids.flatMap(k => typeof k === 'string' ? names(k) : [k])); return e; };
// the two names never break at their hyphen
const names = s => s.split(/(HeurTS-(?:Tailored|General))/).map((x, i) => i % 2 ? Object.assign(document.createElement('span'), {className: 'nb', textContent: x}) : x).filter(x => x !== '');
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), ok = Number.isFinite;

// ---------- files, from the server or embedded in the single-file copy ----------
const embedded = path => document.querySelector(`script[data-file="${path}"]`);
async function unzip(b) { return b[0] === 31 && b[1] === 139 ? new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()) : b; }
async function bytes(path, tick = () => {}) {
  const e = embedded(path);
  if (e) { const s = atob(e.textContent), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); tick(b.length); await new Promise(r => setTimeout(r)); return unzip(b); }
  const r = await fetch(path); if (!r.ok) throw new Error(`${path} could not be loaded (${r.status})`);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const {done, value} = await rd.read(); if (done) break; parts.push(value); n += value.length; tick(value.length); }
  const b = new Uint8Array(n); let at = 0; for (const p of parts) { b.set(p, at); at += p.length; } return unzip(b);
}
const text = async p => new TextDecoder().decode(await bytes(p)), json = async p => JSON.parse(await text(p));

// ---------- the paper strip ----------
const S = (t, a = {}) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); return e; };
const num = v => { const a = Math.abs(v); return !ok(v) ? 'missing' : a >= 1e6 ? (v/1e6).toFixed(2) + 'M' : a >= 1e5 ? (v/1e3).toFixed(1) + 'k' : a >= 100 ? Math.round(v).toLocaleString('en') : v.toFixed(a < 1 ? 3 : a < 10 ? 2 : 1); };
const tickText = v => { const a = Math.abs(v); return a >= 1e6 ? +(v/1e6).toPrecision(4) + 'M' : a >= 1e4 ? +(v/1e3).toPrecision(4) + 'k' : String(+v.toPrecision(4)); };
function step(range, n) { const raw = range/n, p = 10**Math.floor(Math.log10(raw)); return [1, 2, 2.5, 5, 10].map(x => x*p).find(x => x >= raw*.999); }
class Strip {
  constructor(host, opt) {
    this.host = host; this.opt = opt; this.svg = S('svg', {tabindex: 0}); host.append(this.svg); this.kb = null; this.tool = 'draw'; this.id = host.id; this.raf = 0;
    let w = 0; new ResizeObserver(() => { if (host.clientWidth !== w) { w = host.clientWidth; if (this.m) this.render(); } }).observe(host);
    const s = this.svg; this.pad = el('div', {className: 'pad', hidden: true}); host.append(this.pad); // the pad covers the part you draw on, so a finger draws there and scrolls everywhere else
    for (const p of [s, this.pad]) { p.addEventListener('pointerdown', e => this.down(e)); p.addEventListener('pointermove', e => this.move(e)); for (const t of ['pointerup', 'pointercancel']) p.addEventListener(t, e => this.up(e)); p.addEventListener('pointerleave', () => this.untip()); } s.addEventListener('keydown', e => this.key(e)); s.addEventListener('blur', () => { this.untip(); this.kb = null; this.knob(); });
  }
  set(m) { this.m = m; this.render(); }
  get W() { return this.host.clientWidth; }
  x(i) { return this.L + (i + this.m.N)/(this.m.N + this.m.H - 1)*(this.W - this.L - this.R); }
  y(v) { return clamp(this.T + (this.m.hi - v)/(this.m.hi - this.m.lo)*(this.B - this.T), this.T - 8, this.B + 8); }
  path(a, from) { let s = '', pen = 0; a.forEach((v, j) => { if (!ok(v)) { pen = 0; return; } s += (pen ? 'L' : 'M') + this.x(j + from).toFixed(1) + ' ' + this.y(v).toFixed(1); if (!pen && !ok(a[j + 1])) s += 'h.01'; pen = 1; }); return s; }
  render() {
    const m = this.m, W = this.W, small = W < 760, Ht = m.height || (small ? 330 : clamp(innerHeight*.5, 360, 470)); cancelAnimationFrame(this.raf);
    this.L = small ? 46 : Math.max(66, (W - 1360)/2 + 48); this.R = small ? 14 : Math.max(48, (W - 1360)/2 + 48); this.T = m.top || 34; this.B = Ht - 58; this.H = Ht;
    const s = this.svg; s.replaceChildren(); s.setAttribute('viewBox', `0 0 ${W} ${Ht}`); s.setAttribute('height', Ht); s.setAttribute('aria-label', m.label); s.setAttribute('role', m.draw ? 'slider' : 'img'); if (m.draw) { s.setAttribute('aria-valuemin', Math.round(m.lo)); s.setAttribute('aria-valuemax', Math.round(m.hi)); s.setAttribute('aria-valuenow', Math.round(m.lo)); } this.pad.hidden = !m.draw; if (m.draw) { const a = this.x(m.draw.from), b = this.x(m.draw.from + m.draw.y.length - 1); Object.assign(this.pad.style, {left: a + 'px', width: b - a + 'px', top: '22px', height: Ht - 68 + 'px'}); }
    // printed grid, aligned with the time steps and with round values
    let g0 = '', g1 = ''; const px = this.x(1) - this.x(0), sub = m.per/(m.sub || 4), first = Math.ceil((0 - this.L)/px/m.per)*m.per - m.N, last = m.H + (this.R/px);
    for (let i = first - m.per; i <= last + m.per; i += sub) { const x = this.x(i); if (x < 0 || x > W) continue; Math.abs(i/m.per - Math.round(i/m.per)) < 1e-6 ? g1 += `M${x.toFixed(1)} 22V${Ht - 46}` : px*sub > 5 ? g0 += `M${x.toFixed(1)} 22V${Ht - 46}` : 0; }
    const st = m.step || step(m.hi - m.lo, small ? 4 : 6), lab = []; for (let v = Math.ceil(m.lo/st*5)*st/5, k = 0; v <= m.hi + 1e-9 && k < 80; v += st/5, k++) { const y = this.y(v).toFixed(1); if (Math.abs(v/st - Math.round(v/st)) < 1e-6) { g1 += `M0 ${y}H${W}`; lab.push([v, y]); } else g0 += `M0 ${y}H${W}`; }
    s.append(S('path', {d: g0, class: 'g0'}), S('path', {d: g1, class: 'g1'}), S('rect', {x: this.x(0), y: 22, width: Math.max(0, W - this.x(0)), height: Ht - 68, class: 'blank'}));
    for (const b of m.bands || []) { const a = Math.max(this.x(b[0]), 0), z = Math.min(this.x(b[1]), W); if (z - a < 2) continue; s.append(S('rect', {class: 'band', x: a.toFixed(1), y: 22, width: (z - a).toFixed(1), height: Ht - 68})); }
    const holes = S('g'); for (let x = 14; x < W; x += 28) for (const y of [11, Ht - 11]) holes.append(S('circle', {cx: x, cy: y, r: 4.6, class: 'hole'})); s.append(holes);
    for (const [v, y] of lab) { const t = S('text', {x: this.L - 9, y: +y + 5, 'text-anchor': 'end'}); t.textContent = tickText(v); s.append(t); }
    const every = m.every ? m.every(small) : 1; for (let k = -Math.floor(m.N/m.per); k*m.per < m.H; k++) { if (((k % every) + every) % every) continue; const x = this.x(k*m.per + (m.mid ? m.per/2 : 0)); if (x < this.L - 4 || x > W - 24) continue; const t = S('text', {x, y: Ht - 28, 'text-anchor': 'middle'}); t.textContent = m.when(k, small); s.append(t); }
    s.append(S('line', {x1: this.x(0), x2: this.x(0), y1: 22, y2: Ht - 46, class: 'now'}));
    // data
    const id = 'c-' + this.id, clip = S('clipPath', {id}); this.clip = S('rect', {x: 0, y: 0, width: W, height: Ht}); clip.append(this.clip); s.append(clip); this.nibs = []; this.lines = {};
    for (const l of m.layers || []) {
      const g = S('g', l.wipe ? {'clip-path': `url(#${id})`} : {}); s.append(g);
      if (l.lo) { const up = l.lo.map((v, j) => [this.x(j), this.y(v)]), dn = l.hi.map((v, j) => [this.x(j), this.y(v)]).reverse(); g.append(S('path', {class: 'r ' + l.c, d: 'M' + up.concat(dn).map(p => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('L') + 'Z'})); }
      else { const p = S('path', {class: 'l ' + l.c, d: this.path(l.y, l.from || 0)}); g.append(p); if (l.key) this.lines[l.key] = p; if (l.nib) this.nibs.push([l]); }
    }
    const tags = (m.layers || []).filter(l => l.tag).map(l => { const a = l.y.slice(Math.floor(m.H*.72)).filter(ok).map(v => this.y(v)); return {l, top: Math.min(...a), low: Math.max(...a), mid: a.reduce((p, q) => p + q, 0)/a.length}; }).sort((a, b) => a.mid - b.mid);
    tags.forEach(({l, top, low}, i) => { const t = S('text', {class: 'tag ' + l.c, x: this.x(m.H - 1) - 2, 'text-anchor': 'end', y: i ? Math.min(low + 22, Ht - 54) : Math.max(top - 12, 40)}); t.textContent = l.tag; s.append(t); if (l.wipe) t.setAttribute('clip-path', `url(#${id})`); });
    let seen = -99; for (const b of (m.bands || []).slice().sort((p, q) => p[0] - q[0])) { const a = Math.max(this.x(b[0]), 0), z = Math.min(this.x(b[1]), W); if (z - a < 2) continue; const t = S('text', {class: 'flag', y: 40, 'text-anchor': 'middle'}); t.textContent = b[2]; s.append(t); const w = t.getComputedTextLength(), x = clamp((a + z)/2, w/2 + 6, W - w/2 - 6); if (x - w/2 < seen + 8) t.setAttribute('y', 58); t.setAttribute('x', x); seen = x + w/2; }
    for (const n of this.nibs) { const one = n[0].c.includes('one'), r = one ? 2.6 : 4.5; n[1] = S('path', {class: 'nib ' + n[0].c, d: one ? `M0 0L9 ${-r}V${r}Z` : `M-1 0L13 ${-r}H${small ? 13 : 34}V${r}H13Z`}); s.append(n[1]); }
    if (m.note) { const t = S('text', {class: 'note', x: this.x(m.note[1]), y: this.T + 16, 'text-anchor': 'middle'}); t.textContent = m.note[0]; s.append(t); this.noteEl = t; }
    this.curL = S('line', {class: 'cur', y1: 22, y2: Ht - 46, visibility: 'hidden'}); this.kn = S('g', {visibility: 'hidden', class: m.knob || ''}); this.kn.append(S('circle', {r: 7, class: 'knob'})); s.append(this.curL, this.kn); this.nibAt(m.H - 1); this.knob(); this.opt.placed?.(this);
  }
  nibAt(f) { const i = clamp(Math.floor(f), 0, this.m.H - 1), j = Math.min(i + 1, this.m.H - 1), r = f - i; for (const [l, e] of this.nibs) { const a = l.y[i], b = l.y[j], v = ok(b) ? a + (b - a)*clamp(r, 0, 1) : a; ok(v) ? e.setAttribute('transform', `translate(${this.x(Math.min(f, this.m.H - 1)).toFixed(1)} ${this.y(v).toFixed(1)})`) : 0; e.style.visibility = ok(v) ? '' : 'hidden'; } }
  wipe(ms = 1300) { cancelAnimationFrame(this.raf); if (calm()) return Promise.resolve(); return new Promise(done => { let t0; const go = t => { t0 ??= t; const q = Math.min(1, (t - t0)/ms), f = q*(this.m.H - 1); this.clip.setAttribute('width', this.x(f)); this.nibAt(f); if (q < 1) this.raf = requestAnimationFrame(go); else { this.clip.setAttribute('width', this.W); done(); } }; this.raf = requestAnimationFrame(go); }); }
  // drawing with a pointer
  at(e) { const r = this.svg.getBoundingClientRect(); return [(e.clientX - r.left - this.L)/(this.W - this.L - this.R)*(this.m.N + this.m.H - 1) - this.m.N, this.m.hi - (e.clientY - r.top - this.T)/(this.B - this.T)*(this.m.hi - this.m.lo)]; }
  inside(i) { const d = this.m.draw; return d && i > d.from - .8 && i < d.from + d.y.length - .2; }
  down(e) { if (e.button) return; const [i, v] = this.at(e); if (!this.inside(i)) { this.tip(i, e); return; } e.currentTarget.setPointerCapture(e.pointerId); this.untip(); this.m.draw.start?.(); this.last = null; this.live = true; this.stroke(i, v); }
  stroke(i, v) { const d = this.m.draw, j = clamp(Math.round(i) - d.from, 0, d.y.length - 1); v = this.tool === 'erase' ? NaN : clamp(v, d.min, d.max); const [a, b] = this.last ?? [j, v], n = Math.abs(j - a); for (let k = 0; k <= n; k++) d.y[n ? a + Math.sign(j - a)*k : j] = n && ok(b) && ok(v) ? b + (v - b)*k/n : v; this.last = [j, v]; this.noteEl?.remove(); this.lines.draw?.setAttribute('d', this.path(d.y, d.from)); d.edit?.(); }
  move(e) { const [i, v] = this.at(e); if (this.live) this.stroke(i, v); else if (e.pointerType !== 'touch' || !this.inside(i)) this.tip(i, e); }
  up() { if (!this.live) return; this.live = false; this.m.draw.done?.(); }
  // drawing with the keyboard, or reading values when there is nothing to draw
  key(e) {
    const m = this.m, d = m.draw, dir = {ArrowLeft: -1, ArrowRight: 1}[e.key], ud = {ArrowUp: 1, ArrowDown: -1}[e.key];
    if (d) { const n = d.y.length, st = Math.max(1, Math.round(n/56)); if (dir) this.kb = clamp((this.kb ?? 0) + dir*(this.kb == null ? 0 : e.shiftKey ? st*4 : st), 0, n - 1); else if (ud) { const k = this.kb ??= 0; if (!e.repeat) d.start?.(); if (d.fill) d.fill(); const by = ud*(m.hi - m.lo)*(e.shiftKey ? .1 : .02), base = ok(d.y[k]) ? d.y[k] : (m.hi + m.lo)/2; for (let q = -st; q <= st; q++) if (k + q >= 0 && k + q < n) { const w = 1 - Math.abs(q)/(st + 1), o = ok(d.y[k + q]) ? d.y[k + q] : base; d.y[k + q] = clamp(o + by*w, d.min, d.max); } this.noteEl?.remove(); this.lines.draw?.setAttribute('d', this.path(d.y, d.from)); d.edit?.(); d.done?.(); } else return; e.preventDefault(); this.knob(); }
    else if (dir) { this.kb = clamp((this.kb ?? -1) + dir*(e.shiftKey ? m.per : 1), -m.N, m.H - 1); this.tip(this.kb); e.preventDefault(); }
  }
  knob() { const d = this.m?.draw; if (!this.kn) return; if (!d || this.kb == null) { this.kn.setAttribute('visibility', 'hidden'); return; } const i = this.kb + d.from, v = d.y[this.kb]; this.kn.setAttribute('visibility', 'visible'); this.kn.setAttribute('transform', `translate(${this.x(i)} ${this.y(ok(v) ? v : (this.m.lo + this.m.hi)/2)})`); this.svg.setAttribute('aria-valuenow', ok(v) ? Math.round(v) : 0); this.svg.setAttribute('aria-valuetext', `${this.m.name(i)}, ${ok(v) ? num(v) : 'empty'}`); }
  tip(i) { const m = this.m; i = clamp(Math.round(i), -m.N, m.H - 1); const rows = m.read?.(i); if (!rows) { this.untip(); return; } const x = this.x(i), r = this.svg.getBoundingClientRect(), t = $('tip'); this.curL.setAttribute('x1', x); this.curL.setAttribute('x2', x); this.curL.setAttribute('visibility', 'visible'); t.replaceChildren(el('b', {}, m.name(i)), ...rows.map(([c, a, v]) => el('div', {}, el('span', {}, ...(c ? [el('i', {className: 'ln ' + c})] : []), a), el('span', {}, v)))); t.hidden = false; const w = t.offsetWidth, left = r.left + x + 14 + w > innerWidth - 6 ? r.left + x - w - 14 : r.left + x + 14; t.style.left = clamp(left, 6, innerWidth - w - 6) + scrollX + 'px'; t.style.top = r.top + scrollY + 40 + 'px'; if (document.activeElement === this.svg) this.svg.setAttribute('aria-valuetext', t.innerText.replace(/\n/g, ' ')); }
  untip() { $('tip').hidden = true; this.curL?.setAttribute('visibility', 'hidden'); }
}

// ---------- Python in a worker ----------
const Engine = {
  state: 'idle', next: null, busy: false,
  async start(progress) {
    this.state = 'loading';
    try {
      const size = JSON.parse($('engine').textContent), all = Object.values(size).reduce((a, b) => a + b, 0); let got = 0; const V = 'vendor/pyodide/', get = f => bytes(V + f, n => progress(got += n, all));
      const lock = JSON.parse(new TextDecoder().decode(await get('pyodide-lock.json'))); const [core, asm, wasm, std, numpy] = await Promise.all(['pyodide.mjs', 'pyodide.asm.mjs.gz', 'pyodide.asm.wasm.gz', 'python_stdlib.zip', lock.packages.numpy.file_name].map(get));
      progress(all, all, 'Starting Python'); const [runner, scipy, code, src, blind] = await Promise.all([text('assets/runner.py'), text('assets/small_scipy.py'), text('assets/worker.js'), sources, Promise.all(site.blind.map(p => text(p.file)))]), last = src.length - 1;
      this.w = new Worker(URL.createObjectURL(new Blob([code], {type: 'text/javascript'})), location.protocol === 'file:' ? {} : {type: 'module'}); // a page opened from disk may only start a classic worker
      await new Promise((yes, no) => { this.w.onerror = e => no(new Error(e.message || 'The worker could not start')); this.w.onmessage = ({data: d}) => { if (d.type === 'stage') progress(all, all, d.text); if (d.type === 'ready') yes(); if (d.type === 'error') no(new Error(d.text)); }; this.w.postMessage({type: 'start', files: {core, asm, wasm, std, numpy}, lock, runner, scipy, combine: src[last], sources: src.slice(0, last).map((s, i) => [site.programs[i].name, s]), blind: blind.map((s, i) => [site.blind[i].name, s])}, [asm.buffer, wasm.buffer, std.buffer, numpy.buffer]); });
      this.state = 'ready'; this.w.onmessage = ({data: d}) => { this.busy = false; const cb = this.cb; if (this.next) this.send(); if (d.type === 'result') cb(d); else console.warn(d.text); };
    } catch (e) { this.state = 'failed'; this.w?.terminate(); throw e; }
  },
  run(job, cb) { this.next = [job, cb]; if (!this.busy) this.send(); }, // keeps only the newest request
  send() { const [j, cb] = this.next; this.next = null; this.busy = true; this.cb = cb; this.w.postMessage({type: 'run', ...j}); }
};

let site, sources, sketches, tryOut;
const press = (box, on) => box.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(on(b))));
// The last step of the combined forecaster on the short form of each program, the same as mix() in runner.py
function mix(q, K, H, w, g, p, n, floor) {
  const sum = w.reduce((a, b) => a + b, 0), r = Array.from({length: 4}, (_, k) => Array.from({length: H}, (_, j) => { let t = 0; for (let i = 0; i < K; i++) if (w[i]) t += w[i]*q[(i*4 + k)*H + j]; return t/sum; }));
  if (g) { const at = (4*K + 3)*H, c = [0]; for (let j = 0; j < H; j++) c.push(c[j] + q[at + j] - r[3][j]);
    for (let j = 0; j < H; j++) { let d = c[j + 1] - c[j]; if (p > 1) { const a = Math.max(0, j - (p >> 1)), b = Math.min(H, j - (p >> 1) + p); d = (c[b] - c[a])/(b - a); } d *= (j + 1)/(j + 1 + n/8)*g; for (let k = 0; k < 3; k++) { r[k][j] += d; if (floor) r[k][j] = Math.max(0, r[k][j]); } } }
  return r.slice(0, 3);
}
window.mixForCheck = mix;

// ---------- 1. draw ----------
function drawing() {
  const K = site.programs.length - 1, up = Array(K + 1).fill(true), W = site.programs.map(p => p.w), undo = []; let mode, y, q = null, sketch = 0, touched = false, hot = -1, last = 0;
  const run = el('div', {className: 'runner', hidden: true}); const strip = new Strip($('s-draw'), {placed: s => { if (s.W >= 760) { run.style.left = (s.x(0) + s.W - s.R)/2 + 'px'; run.style.top = s.H*.46 + 'px'; } }}); $('s-draw').append(run);
  const unit = {hour: ['day', 'Day', 24], day: ['week', 'Week', 7], month: ['year', 'Year', 12]};
  const status = t => $('d-status').textContent = t, row = (a, k) => Array.from(q.q.slice(k*a, k*a + a)), some = () => up.slice(0, K).some(Boolean);
  const ours = () => { const f = y.filter(ok); return mix(q.q, K, mode.H, W.slice(0, K).map((w, i) => up[i] ? w : 0), up[K] ? q.g : 0, q.p, y.length, Math.min(...f) >= 0); };
  function model() {
    const [, U, m] = unit[mode.id], N = mode.n, H = mode.H, L = []; let avg, old;
    if (q) { old = row(H, 4*K + 1); if (some()) { avg = ours(); L.push({lo: avg[0], hi: avg[2], c: 'ours', wipe: 1}); } for (let i = 0; i < K; i++) L.push({y: row(H, 4*i + 1), c: 'one' + (up[i] ? '' : ' up') + (hot === i ? ' hot' : ''), wipe: 1, key: 'p' + i}); L.push({y: old, c: 'blind', wipe: 1, nib: 1, tag: innerWidth < 760 ? 'Without' : 'Without the observations', key: 'blind'}); if (avg) L.push({y: avg[1], c: 'ours', wipe: 1, nib: 1, tag: innerWidth < 760 ? 'Average' : 'Average of the programs', key: 'avg'}); }
    L.push({y, from: -N, c: 'ink', key: 'draw'});
    return {N, H, per: m, sub: mode.id === 'day' ? 7 : 4, lo: 0, hi: 110, step: 20, mid: true, layers: L, every: small => mode.id === 'month' ? (small ? 2 : 1) : small ? 4 : mode.id === 'hour' ? 2 : 1, when: k => `${U} ${k + N/m + 1}`, name: i => `${U} ${Math.floor((i + N)/m) + 1}, ${mode.id} ${(i + N) % m + 1}`, label: `Paper strip. Your line has ${N} points and the programs forecast the next ${H}. Left and right move along the line, up and down change it.`, note: touched ? null : ['Draw over this line', -N*.5],
      draw: {y, from: -N, min: 0, max: 100, start() { undo.push(y.slice()); if (undo.length > 30) undo.shift(); $('k-undo').disabled = false; if (!touched) { touched = true; caption(); } }, edit: changed, done: () => compute(false)},
      read: i => i < 0 || !q ? null : [...(avg ? [['ours', 'Average of the programs', num(avg[1][i])], ['', 'Range', `${num(avg[0][i])} to ${num(avg[2][i])}`]] : []), ['blind', 'Without the observations', num(old[i])]]};
  }
  const show = () => strip.set(model());
  function caption() { const s = mode.sketches[sketch], c = $('d-cap'); if (touched) { c.replaceChildren(); return; } c.replaceChildren(...(s.obs ? [el('a', {href: '#ob' + s.obs}, `Observation ${s.obs}`), ` ${s.see}`] : [s.see])); }
  function changed() { if (Engine.state === 'ready') compute(true); else if (q) { q = null; const live = strip.live; show(); strip.live = live; ask(); } else ask(); }
  function ask() {
    if (Engine.state === 'loading') { run.hidden = false; return; }
    if (Engine.state === 'failed') return; run.hidden = false; const mb = Math.round(Object.values(JSON.parse($('engine').textContent)).reduce((a, b) => a + b, 0)/1e6);
    run.replaceChildren(el('button', {type: 'button', className: 'key main', onclick: load}, 'Run the programs'), el('p', {}, `The first run loads Python, ${mb} MB.`)); status('Your line has changed. Run the programs to see their forecast.');
  }
  async function load() {
    const bar = el('i'), p = el('p', {}, 'Loading Python'); run.replaceChildren(el('div', {className: 'bar', role: 'progressbar', 'aria-label': 'Loading Python'}, bar), p); status('Loading Python. You can keep drawing.');
    let stage = '', t0 = 0; const tick = setInterval(() => { if (stage) p.textContent = `${stage}, ${Math.round((performance.now() - t0)/1000)} s`; }, 500); // the last part has no known length, so it counts seconds
    try { await Engine.start((a, b, t) => { if (t) { if (!stage) { t0 = performance.now(); bar.style.width = ''; bar.parentNode.classList.add('busy'); bar.parentNode.removeAttribute('aria-valuenow'); } stage = t; return; } bar.style.width = 100*a/b + '%'; bar.parentNode.setAttribute('aria-valuenow', Math.round(100*a/b)); p.textContent = `${(a/1e6).toFixed(1)} of ${(b/1e6).toFixed(1)} MB`; }); p.textContent = 'Running the programs'; stage = 'Running the programs'; compute(false, true); }
    catch (e) { console.warn(e); run.replaceChildren(el('p', {}, 'Python could not start in this browser. The ready-made lines above still work.')); status(''); }
    clearInterval(tick);
  }
  function compute(quiet, wipe) {
    if (Engine.state !== 'ready') { if (touched) ask(); return; } if (y.filter(ok).length < 1) { q = null; show(); status('Draw at least one point.'); return; }
    const me = mode; Engine.run({y: Float64Array.from(y), H: mode.H, m: mode.m, freq: mode.freq}, d => { run.hidden = true; if (me !== mode) return; q = d; const live = strip.live, l = strip.last, kb = strip.kb; show(); strip.live = live; strip.last = l; strip.kb = kb; strip.knob(); if (wipe) strip.wipe(); last = d.ms; if (!quiet || !strip.live) report(); });
  }
  function report() { const n = up.slice(0, K).filter(Boolean).length; status(n ? (last ? `The programs ran in ${(last/1000).toFixed(1)} s on this device. ` : 'This forecast was computed ahead of time by the same programs. ') + (n < K ? `The average now uses ${n} of eleven programs. ` : '') + (up[K] ? '' : 'The last step is switched off.') : 'All pens are lifted, so only the blind programs are left.'); }
  function pick(k) { sketch = k; const s = mode.sketches[k]; y = s.y.map(v => v ?? NaN); q = {q: s.q.concat(s.blind, s.level), g: s.g, p: s.p}; touched = false; last = 0; undo.length = 0; $('k-undo').disabled = true; if (Engine.state !== 'loading') run.hidden = true; press($('k-sketch'), b => +b.dataset.i === k); show(); strip.wipe(); report(); caption(); }
  function setMode(id, k = 0) { mode = sketches.find(x => x.id === id); press($('k-mode'), b => b.dataset.id === id); $('k-copy').textContent = 'Repeat first ' + unit[id][0]; $('k-sketch').replaceChildren(...mode.sketches.map((s, i) => el('button', {type: 'button', className: 'key', 'data-i': i, onclick: () => pick(i)}, s.name))); pick(k); }
  sketches.forEach(m => $('k-mode').append(el('button', {type: 'button', className: 'key', 'data-id': m.id, onclick: () => setMode(m.id)}, m.id)));
  $('k-tool').addEventListener('click', e => { const t = e.target.dataset.tool; if (t) { strip.tool = t; $('k-tool').querySelectorAll('[data-tool]').forEach(b => b.setAttribute('aria-pressed', String(b === e.target))); } });
  const act = f => { undo.push(y.slice()); $('k-undo').disabled = false; touched = true; caption(); f(); q = Engine.state === 'ready' ? q : null; show(); compute(false); };
  $('k-copy').onclick = () => act(() => { const m = unit[mode.id][2]; for (let i = m; i < y.length; i++) y[i] = y[i - m]; });
  $('k-undo').onclick = () => { if (!undo.length) return; const o = undo.pop(); y = o; $('k-undo').disabled = !undo.length; q = Engine.state === 'ready' ? q : null; show(); compute(false); };
  const box = [['From the observations', 0, 8], ['Developed', 8, K], ['Last step', K, K + 1]].map(([t, a, b]) => { const g = el('div', {className: 'set'}, el('div', {className: 'pens'}), el('p', {}, t)); $('rack').append(g); return [g.firstChild, a, b]; });
  site.programs.forEach((p, i) => { const b = el('button', {type: 'button', className: 'pen', 'aria-pressed': 'true', 'aria-label': p.name, title: p.name}); b.innerHTML = '<svg viewBox="0 0 22 66" aria-hidden="true"><path d="M11 0L16 13H6Z"/><rect x="4" y="13" width="14" height="36"/><rect class="cap" x="5" y="50" width="12" height="60"/></svg>'; b.append(el('span', {}, i < K ? String(i < 8 ? i + 1 : i - 7) : '')); b.onclick = () => { up[i] = !up[i]; b.setAttribute('aria-pressed', String(up[i])); show(); report(); }; const h = v => () => { hot = v < K ? v : -1; const l = strip.lines['p' + i]; l?.classList.toggle('hot', v >= 0); strip.svg.classList.toggle('dim', v >= 0 && v < K); }; b.onpointerenter = b.onfocus = h(i); b.onpointerleave = b.onblur = h(-1); box.find(([, a, z]) => i >= a && i < z)[0].append(b); });
  tryOut = (m, k) => setMode(m, k);
  setMode('hour');
}

// ---------- the page of observations and the tabs ----------
function reading() {
  const all = [...document.querySelectorAll('#card details')]; $('o-lang').onclick = e => { const l = e.target.dataset.l; if (!l) return; press($('o-lang'), b => b === e.target); document.querySelectorAll('#card .full>[lang],#card .ob-head>[lang]').forEach(d => d.hidden = d.lang !== l); };
  const label = () => { const o = all.every(d => d.open); $('o-all').textContent = o ? 'Close all' : 'Open all of them'; $('o-all').setAttribute('aria-pressed', String(o)); }; $('o-all').onclick = () => { const o = !all.every(d => d.open); all.forEach(d => d.open = o); label(); }; all.forEach(d => d.addEventListener('toggle', label));
  const jump = () => { const d = /^#ob\d+$/.test(location.hash) && document.querySelector(location.hash); if (d) { $('obs').open = true; d.open = true; d.scrollIntoView({block: 'center'}); } }; addEventListener('hashchange', jump); jump(); document.addEventListener('click', e => { if (e.target.closest?.('a[href^="#ob"]') && e.target.hash === location.hash) jump(); });
  const tabs = [...$('k-tab').children], open = i => tabs.forEach((t, k) => { t.setAttribute('aria-selected', String(k === i)); t.tabIndex = k === i ? 0 : -1; $('pan-' + k).hidden = k !== i; });
  tabs.forEach((t, i) => { t.onclick = () => open(i); t.onkeydown = e => { const d = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (d) { const k = (i + d + tabs.length) % tabs.length; open(k); tabs[k].focus(); e.preventDefault(); } }; });
}

// ---------- replay data ----------
const DAY = 864e5, cache = {}, day = (t, o = {}) => new Date(t).toLocaleDateString('en-GB', {day: 'numeric', month: 'short', timeZone: 'UTC', ...o});
const start = w => Date.parse(site.first_day) + w*7*DAY, week = w => `${day(start(w))} to ${day(start(w) + 6*DAY)}`;
async function rows(s, t) { // values are stored as steps from one point to the next, in two byte planes
  const b = await (cache[s.id] ??= bytes(s.bin)), n = s.w.length, H = s.H, len = s.N + 12*H, v = new DataView(b.buffer, b.byteOffset), lo = v.getFloat64(16*t, true), st = v.getFloat64(16*t + 8, true), hi = 16*n + t*len, low = hi + n*len; let at = 0;
  const row = k => { let c = 0; return Array.from({length: k}, () => { c = c + (b[hi + at] << 8 | b[low + at]) & 65535; at++; return c ? lo + (c - 1)*st : NaN; }); }, three = () => [row(H), row(H), row(H)];
  return {hist: row(s.N), real: row(H), tailored: three(), general: three(), c2: three(), c3: row(H), c3x: row(H), w: s.w[t]};
}
const stamp = (s, w, i) => { const t = new Date(start(w) + i*DAY/s.per_day), d = day(+t, {weekday: 'short'}); return s.per_day > 1 ? `${d}, ${t.toISOString().slice(11, 16)}` : d; };
const past = s => innerWidth < 760 ? Math.round(s.N/2) : s.N, daily = s => s.per_day === 1, cycle = s => daily(s) ? 7 : s.per_day, naive = s => `Repeating the last ${daily(s) ? 'week' : 'day'}`;
const base = (s, w) => ({N: past(s), H: s.H, per: daily(s) ? 7 : s.per_day, sub: daily(s) ? 7 : 4, every: small => daily(s) ? (small ? 2 : 1) : small ? 7 : 2, when: k => day(start(w) + k*DAY*(daily(s) ? 7 : 1)), name: i => stamp(s, w, i)});
function span(L, pad = .06) { const a = L.flat().filter(ok); let lo = Math.min(...a), hi = Math.max(...a); const p = (hi - lo)*pad || Math.abs(hi)*.1 || 1; return [lo >= 0 && lo - p < 0 ? -p*.4 : lo - p, hi + p]; }

// ---------- a program as a listing ----------
const listings = {};
function hue(l, doc) {
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;'); if (doc) return `<span class="c">${esc(l)}</span>`;
  const c = l.match(/^((?:[^#'"]|'[^']*'|"[^"]*")*)(#.*)$/), [a, b] = c ? [c[1], c[2]] : [l, ''];
  return esc(a).replace(/^(\s*)def (\w+)/, '$1def <span class="d">$2</span>').replace(/\b(def|return|for|in|if|else|elif|import|from|as|with|while|not|and|or|lambda|continue|break|try|except|raise|pass)\b(?![^<]*>)/g, '<span class="k">$1</span>') + (b ? `<span class="c">${esc(b)}</span>` : '');
}
async function listing(box, s) {
  const src = await (listings[s.id] ??= text(s.file)), L = src.replace(/\n$/, '').split('\n'); let doc = false;
  const pre = el('pre', {}); pre.innerHTML = L.map((l, k) => { const q = l.split('"""').length - 1, was = doc; if (q % 2) doc = !doc; const ind = l.match(/^ */)[0].length; return `<span data-n="${k + 1}" style="--i:${ind}">${hue(l.slice(ind), was || q > 0) || ' '}</span>`; }).join('');
  const copy = el('button', {type: 'button', className: 'key', onclick: async () => { try { await navigator.clipboard.writeText(src); copy.textContent = 'Copied'; } catch { copy.textContent = 'Copy failed'; } setTimeout(() => copy.textContent = 'Copy', 1500); }}, 'Copy');
  const get = el('a', {className: 'key', download: s.id + '.py', href: embedded(s.file) ? URL.createObjectURL(new Blob([src], {type: 'text/plain'})) : s.file}, 'Download'), code = el('div', {className: 'code', tabIndex: 0, role: 'region', 'aria-label': `Program for ${s.title}, ${s.place}`}, pre), where = el('span', {className: 'where'});
  box.replaceChildren(el('div', {className: 'l-head'}, el('div', {}, el('h3', {}, `Written by ${s.writer}`), el('p', {}, `${L.length} lines, ${(s.bytes/1000).toFixed(1)} KB. `, where)), el('div', {className: 'keys'}, copy, get)), code);
  const go = k => { const t = pre.children[Math.max(0, k - 2)]; code.scrollTo({top: Math.max(0, t.offsetTop - 6), behavior: calm() ? 'auto' : 'smooth'}); };
  return lines => { [...pre.children].forEach((e, k) => e.classList.toggle('at', lines.some(([a, b]) => k + 1 >= a && k + 1 <= b))); where.replaceChildren('Marked lines ', ...lines.flatMap(([a, b], i) => [...(i ? [', '] : []), el('button', {type: 'button', onclick: () => go(a)}, a === b ? String(a) : `${a} to ${b}`)])); go(lines[0][0]); };
}

// ---------- 1. what it noticed, what it wrote, how it did ----------
const WHO = [['ours', 'HeurTS-Tailored', 'Tailored', 'tailored', 2], ['gen', 'HeurTS-General', 'General', 'general', 3], ['c2', 'Chronos-2', 'Chronos-2', 'c2', 4]];
const least = r => { const v = WHO.map(w => r[w[4]] ?? Infinity), m = Math.min(...v); return ok(m) ? v.indexOf(m) : -1; };
const fill = (e, L, v) => { e.replaceChildren(...L.map(([k, n]) => new Option(n, k))); e.value = v; };
function exhibiting() {
  const strip = new Strip($('s-site'), {}), on = {ink: true, ours: true, gen: true, c2: true, range: true}; let a = 0, n = 0, t = 0, d, ticket = 0, mark = null, timer = 0;
  const S0 = () => site.sets[a], at = (ser, wk) => S0().w.findIndex(r => r[0] === ser && r[1] === wk);
  site.sets.forEach((s, i) => $('tiles').append(el('button', {type: 'button', className: 'tile', 'aria-pressed': 'false', onclick: () => source(i)}, Object.assign(S('svg', {viewBox: '0 0 100 28', preserveAspectRatio: 'none', 'aria-hidden': 'true'}), {innerHTML: `<path d="${s.spark}"/>`}), el('b', {}, s.title), el('span', {}, s.place))));
  function bands() { const s = S0(), w = s.w[t][1]; return s.notes[n].bands.map(([from, days, label]) => { const i = (Date.parse(from) - start(w))/DAY*s.per_day - s.tz; return [i - (daily(s) ? .5 : 0), i + days*s.per_day - (daily(s) ? .5 : 0), label]; }).filter(b => b[1] > -past(s) && b[0] < s.H); }
  function draw(wipe) {
    const s = S0(), r = d.w, N = past(s), old = d.hist.slice(-N), L = [], b = bands(); const all = [old, d.real, ...WHO.map(w => d[w[3]][1]), d.tailored[0], d.tailored[2]], [lo, hi] = span(all, .07);
    if (on.range && on.ours) L.push({lo: d.tailored[0], hi: d.tailored[2], c: 'ours', wipe: 1}); if (on.ink) L.push({y: old.concat(d.real), from: -N, c: 'ink'}); for (const w of [WHO[2], WHO[1], WHO[0]]) if (on[w[0]]) L.push({y: d[w[3]][1], c: w[0], wipe: 1, nib: 1});
    strip.set({...base(s, r[1]), lo, hi, top: b.length ? 66 : 40, bands: b, layers: L, height: innerWidth < 760 ? 300 : clamp(innerHeight*.42, 300, 400), label: `${s.title}, ${s.series[r[0]]}, week from ${week(r[1])}. History, what happened and three forecasts. Arrow keys read values.`, read: i => i < 0 ? [['ink', 'What happened', num(old[i + N])]] : [['ink', 'What happened', num(d.real[i])], ...WHO.map(w => [w[0], w[1], num(d[w[3]][1][i])]), ['', 'Tailored, 80% range', `${num(d.tailored[0][i])} to ${num(d.tailored[2][i])}`]]}); if (wipe) strip.wipe(1100);
  }
  function rack() {
    const s = S0(), r = s.w[t], b = least(r), key = (id, name, sw, v, best) => el('button', {type: 'button', className: 'line-key' + (best ? ' best' : ''), 'aria-pressed': String(on[id]), onclick: () => { on[id] = !on[id]; rack(); draw(); }}, el('i', {className: sw}), el('span', {}, name), ...(v == null ? [] : [el('strong', {}, v)]), ...(best ? [el('small', {}, 'lowest')] : []));
    $('x-lines').replaceChildren(el('span', {className: 'unit'}, `Average error in this week, in ${s.unit}`), key('ink', 'What happened', 'ln ink'), ...WHO.map((w, i) => key(w[0], w[1], 'ln ' + w[0], r[w[4]] == null ? 'no reading' : num(r[w[4]]), i === b)), key('range', '80% range', 'bx ours'));
  }
  function weeks() { const s = S0(), r = s.w[t]; $('x-weeks').replaceChildren(...Array.from({length: 8}, (_, k) => { const i = at(r[0], k), b = i < 0 ? -1 : least(s.w[i]); return el('button', {type: 'button', className: 'wk', disabled: i < 0, 'aria-pressed': String(k === r[1]), 'aria-label': `Week from ${week(k)}. ${b < 0 ? 'Too few readings.' : `Lowest error for ${WHO[b][1]}.`}`, onclick: () => { stop(); go(i); }}, el('b', {}, day(start(k))), el('span', {}, ...(b < 0 ? ['no data'] : [el('i', {className: 'ln ' + WHO[b][0]}), WHO[b][2]]))); })); }
  function sum() { const s = S0(), [c, g] = [s.vs.c2[0], s.vs.general[0]], say = v => `${Math.abs(v).toFixed(1)}% ${v < 0 ? 'lower' : 'higher'}`; const lose = s.w.filter(r => least(r) >= 0), k = lose.filter(r => least(r) === 0).length;
    $('x-sum').replaceChildren(el('b', {}, `${s.title}, ${s.place}. `), ...names(`Over all ${s.series.length} series and eight weeks, the error of HeurTS-Tailored is ${say(c)} than that of Chronos-2 and ${say(g)} than that of HeurTS-General. Counting every series and week on its own, it has the lowest of the three errors in ${Math.round(100*k/lose.length)}% of the cases. `), s.id === 'france' ? 'Of all 54 sources, this is the one where tailoring hurt most.' : ''); }
  function notes() {
    const s = S0(), from = {h: 'Seen in the history', c: 'Common sense', b: 'History and common sense'};
    $('x-notes').replaceChildren(...s.notes.map((x, i) => { const b = el('button', {type: 'button', 'aria-pressed': String(i === n)}, x.head); const e = el('article', {className: 'note-card' + (i === n ? ' on' : '')}, el('h3', {}, b), el('p', {className: 'from'}, from[x.from]), el('p', {}, x.see), el('p', {}, x.do)); e.onclick = () => { stop(); note(i); }; return e; }));
  }
  function press3() { [...$('x-notes').children].forEach((e, i) => { e.classList.toggle('on', i === n); e.querySelector('button').setAttribute('aria-pressed', String(i === n)); }); }
  async function go(k, wipe = true) { t = k; const s = S0(), my = ++ticket, x = await rows(s, k); if (my !== ticket) return; d = x; $('x-series').value = s.w[k][0]; rack(); weeks(); draw(wipe); }
  function note(i) { n = i; press3(); mark?.(S0().notes[i].lines); return go(S0().notes[i].at); }
  async function source(i, k = 0) {
    stop(); a = i; n = k; const s = S0(); [...$('tiles').children].forEach((e, j) => e.setAttribute('aria-pressed', String(j === i))); $('x-what').textContent = s.what; fill($('x-series'), s.series.map((x, j) => [j, x]).sort((x, y) => x[1].localeCompare(y[1], 'en', {numeric: true})), s.w[s.notes[k].at][0]); notes(); sum(); mark = null;
    listing($('x-code'), s).then(f => { if (a === i) { mark = f; f(s.notes[n].lines); } }).catch(e => { console.warn(e); $('x-code').replaceChildren(el('p', {className: 'wait'}, 'The program could not be loaded.')); }); await note(k);
  }
  function stop() { clearInterval(timer); timer = 0; $('x-play').textContent = 'Play all weeks'; }
  $('x-play').onclick = () => { if (timer) { stop(); return; } const ser = S0().w[t][0], list = Array.from({length: 8}, (_, k) => at(ser, k)).filter(k => k >= 0); let k = 0; $('x-play').textContent = 'Stop'; go(list[0]); timer = setInterval(() => { if (++k >= list.length) stop(); else go(list[k]); }, 2200); };
  $('x-series').onchange = e => { stop(); const ser = +e.target.value, k = at(ser, S0().w[t][1]); go(k < 0 ? S0().w.findIndex(r => r[0] === ser) : k); };
  source(0);
}

// ---------- 2. around another model ----------
function around() {
  const strip = new Strip($('s-wrap'), {}); let a = 0, t = 0, d, v = 0, ticket = 0, raf = 0;
  const S0 = () => site.sets[a], at = (ser, wk) => S0().w.findIndex(r => r[0] === ser && r[1] === wk);
  function draw(q) { // q runs from 0, the model alone, to 1, after the program
    const s = S0(), r = d.w, N = past(s), old = d.hist.slice(-N), [lo, hi] = span([old, d.real, d.c3, d.c3x], .07), y = q <= 0 ? d.c3 : q >= 1 ? d.c3x : d.c3.map((u, i) => u + (d.c3x[i] - u)*q), L = [{y: old.concat(d.real), from: -N, c: 'ink'}]; if (q > 0) L.push({y: d.c3, c: 'c3 faint'}); L.push({y, c: q > .5 ? 'ours' : 'c3', nib: 1});
    strip.set({...base(s, r[1]), lo, hi, top: 40, layers: L, height: innerWidth < 760 ? 290 : clamp(innerHeight*.38, 280, 360), label: `${s.title}, ${s.series[r[0]]}, week from ${week(r[1])}. Forecast of Chronos-3 Large before and after the program by Claude Opus 5.6. Arrow keys read values.`, read: i => i < 0 ? [['ink', 'What happened', num(old[i + N])]] : [['ink', 'What happened', num(d.real[i])], ['c3', 'Chronos-3 Large', num(d.c3[i])], ['ours', 'After the program', num(d.c3x[i])]]});
  }
  function say() { const s = S0(), [, , , , , x, y] = d.w; if (x == null || y == null) { $('w-sum').textContent = 'This week has too few readings for a score.'; return; } const p = 100*(y/x - 1), all = s.vs.c3[0]; $('w-sum').replaceChildren('This week, the average error goes from ', el('b', {}, num(x)), ' to ', el('b', {}, `${num(y)} ${s.unit}`), Math.abs(p) < .5 ? ', which is about the same. ' : `, which is ${Math.abs(p).toFixed(0)}% ${p < 0 ? 'lower' : 'higher'}. `, `Over all series and weeks of this source, it is ${Math.abs(all).toFixed(1)}% ${all < 0 ? 'lower' : 'higher'}.`); }
  function flip(to) { v = to; press($('w-flip'), b => +b.dataset.v === v); cancelAnimationFrame(raf); if (calm()) { draw(v); return; } let t0; const go = x => { t0 ??= x; const q = Math.min(1, (x - t0)/650), e = q*q*(3 - 2*q); draw(v ? e : 1 - e); if (q < 1) raf = requestAnimationFrame(go); }; raf = requestAnimationFrame(go); }
  function selects() { const s = S0(), [n, w] = s.w[t]; $('w-set').value = a; fill($('w-series'), s.series.map((x, i) => [i, x]).sort((x, y) => x[1].localeCompare(y[1], 'en', {numeric: true})), n); fill($('w-week'), s.w.filter(r => r[0] === n).map(r => [r[1], week(r[1])]), w); }
  async function show(i, k) { a = i; t = k; selects(); const my = ++ticket, x = await rows(S0(), k); if (my !== ticket) return; d = x; cancelAnimationFrame(raf); draw(v); say(); }
  const find = (n, w) => { const k = at(n, w); return k < 0 ? S0().w.findIndex(r => r[0] === n) : k; };
  fill($('w-set'), site.sets.map((s, i) => [i, `${s.title}, ${s.place}`]), 0); $('w-flip').onclick = e => { const x = e.target.dataset.v; if (x != null && d) flip(+x); };
  $('w-set').onchange = e => { a = +e.target.value; show(a, S0().typical); }; $('w-series').onchange = e => show(a, find(+e.target.value, S0().w[t][1])); $('w-week').onchange = e => show(a, find(S0().w[t][0], +e.target.value));
  const i = site.sets.findIndex(s => s.id === 'nantes'); show(i, site.sets[i].notes[1].at);
}

// ---------- 3. guess ----------
function guessing() {
  const strip = new Strip($('s-guess'), {}), first = ['nantes', 'fuelwatch', 'zurich', 'mta', 'norway', 'npm', 'opw', 'elia', 'france'].map(d => site.sets.findIndex(s => s.id === d)).map(a => [a, site.sets[a].typical]), pool = site.sets.flatMap((s, a) => s.w.map((_, b) => [a, b])).filter(([a, b]) => b !== site.sets[a].typical); let deck = []; let turn = 0, s, d, mine, shown = false, held = 0; const won = {You: 0, 'HeurTS-Tailored': 0, 'Chronos-2': 0};
  const filled = () => { const f = mine.slice(), i0 = f.findIndex(ok); if (i0 < 0) return null; let p = d.hist.findLast(ok), at = -1; for (let i = 0; i < f.length; i++) if (ok(f[i])) { for (let j = at + 1; j < i; j++) f[j] = p + (f[i] - p)*(j - at)/(i - at); p = f[i]; at = i; } for (let j = at + 1; j < f.length; j++) f[j] = p; return f; };
  function model(full) {
    const N = past(s), old = d.hist.slice(-N), see = [old]; if (full) see.push(d.real, d.tailored[1], d.c2[1]); let [lo, hi] = span(see, full ? .08 : .22); if (full && mine.some(ok)) { const a = mine.filter(ok); lo = Math.min(lo, ...a); hi = Math.max(hi, ...a); }
    const L = [{y: old, from: -N, c: 'ink'}]; if (full) L.push({y: d.c2[1], c: 'c2', wipe: 1, nib: 1}, {y: d.tailored[1], c: 'ours', wipe: 1, nib: 1}); const f = full && filled(); L.push({y: f || mine, c: 'you', key: 'draw'}); if (full) L.push({y: d.real, c: 'ink', wipe: 1, nib: 1});
    return {...base(s, d.w[1]), lo, hi, layers: L, knob: 'you-knob', label: full ? 'What happened, your line and both forecasts' : `History of ${s.series[d.w[0]]}. Draw the next seven days. Left and right move, up and down set the value.`, note: full || mine.some(ok) ? null : [innerWidth < 760 ? 'Draw here' : 'Draw the next week here', s.H*.5], draw: full ? null : {y: mine, from: 0, min: lo, max: hi, fill() { if (!mine.some(ok)) mine.fill(d.hist.findLast(ok)); }}, read: i => i < 0 ? [['ink', 'What happened', num(old[i + N])]] : full ? [['ink', 'What happened', num(d.real[i])], ...(f ? [['you', 'You', num(f[i])]] : []), ['ours', 'HeurTS-Tailored', num(d.tailored[1][i])], ['c2', 'Chronos-2', num(d.c2[1][i])]] : null};
  }
  // random weeks come from a shuffled deck, so none appears twice
  async function next() { if (!deck.length) deck = pool.slice(); const [a, b] = turn < first.length ? first[turn] : deck.splice(Math.floor(Math.random()*deck.length), 1)[0]; turn++; s = site.sets[a]; $('g-show').disabled = true; $('g-result').replaceChildren(); d = await rows(s, b); mine = Array(s.H).fill(NaN); shown = false; $('g-what').replaceChildren(`${s.series[d.w[0]]}`, el('span', {}, `${s.title}, ${s.place}. The unit is ${s.unit}, and the week to forecast is ${week(d.w[1])}.`)); strip.set(model(false)); $('g-show').disabled = false; }
  function reveal() {
    if (shown) return; shown = true; $('g-show').disabled = true; const again = () => { const c = cycle(s), h = d.hist.slice(); for (let i = 1; i < h.length; i++) if (!ok(h[i])) h[i] = h[i - 1]; return Array.from({length: s.H}, (_, i) => h[h.length - c + i % c]); }; const f = filled(), err = a => { let t = 0, n = 0; d.real.forEach((v, i) => { if (ok(v)) { t += Math.abs(v - a[i]); n++; } }); return t/n; };
    const list = [...(f ? [['You', err(f), 'you']] : []), ['HeurTS-Tailored', err(d.tailored[1]), 'ours'], ['Chronos-2', err(d.c2[1]), 'c2'], [naive(s), err(again()), 'mute']].sort((a, b) => a[1] - b[1]), top = Math.max(...list.map(x => x[1])) || 1, best = list.find(x => x[0] in won)[0]; if (f) won[best]++;
    strip.set(model(true)); strip.wipe(1800); const box = el('div', {className: 'miss'}); for (const [n, v, c] of list) { const b = n === best ? 'best' : ''; box.append(el('span', {className: b}, n), el('i', {style: `width:${Math.max(.5, 100*v/top)}%;background:var(--${c})`}), el('span', {className: 'n ' + b}, `${num(v)} ${s.unit}`)); }
    const played = Object.values(won).reduce((a, b) => a + b, 0); $('g-result').replaceChildren(el('p', {}, el('b', {}, 'Average error over the week, lower is better')), box, el('p', {}, (f ? `Weeks closest to the truth so far. You ${won.You}, HeurTS-Tailored ${won['HeurTS-Tailored']}, Chronos-2 ${won['Chronos-2']}. ` : 'You did not draw a line this time, so this week does not count. ') + (turn <= first.length ? 'The first weeks are typical ones, one from each source, where the gap between the two forecasters is close to the average of the source.' : 'This week was picked at random from all replayed weeks.')));
  }
  $('g-show').onclick = reveal; $('g-next').onclick = next; next();
}

// ---------- start ----------
const themed = [], dark = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
function theme() { $('theme').textContent = dark() ? 'Light' : 'Dark'; $('theme').setAttribute('aria-label', `Switch to ${dark() ? 'light' : 'dark'} colours`); themed.forEach(f => f()); }
$('theme').onclick = () => { document.documentElement.dataset.theme = dark() ? 'light' : 'dark'; theme(); }; matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme); theme();
const soon = (id, f) => { const o = new IntersectionObserver(e => { if (e.some(x => x.isIntersecting)) { o.disconnect(); f(); } }, {rootMargin: '900px'}); o.observe($(id)); };
reading();
(async () => {
  try {
    site = await json('data/site.json'); exhibiting(); soon('around', around); soon('guess', guessing);
    let ready; const open = () => ready ??= (async () => { sketches = await json('data/sketches.json.gz'); sources = Promise.all(site.programs.map(p => text(p.file))); drawing(); })();
    $('draw-box').addEventListener('toggle', () => { const o = $('draw-box').open; $('draw-in').hidden = !o; if (o) open(); });
    document.addEventListener('click', async e => { const b = e.target.closest?.('[data-try]'); if (!b) return; $('draw-box').open = true; $('draw-in').hidden = false; await open(); const [m, k] = b.dataset.try.split(','); tryOut(m, +k); $('bench').scrollIntoView({block: 'start', behavior: calm() ? 'auto' : 'smooth'}); });
  } catch (e) { console.warn(e); $('s-site').replaceChildren(el('p', {className: 'err'}, location.protocol === 'file:' ? 'This copy needs a web server. Open preview/preview.html to read the page from disk.' : 'The data of this page could not be loaded. The results below still work.')); }
})();
})();
