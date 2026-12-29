{
const $ = id => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const col = n => { const e = document.createElement('i'); e.style.color = `var(--${n})`; document.body.append(e); const c = getComputedStyle(e).color; e.remove(); return c; };
const rgb = n => (col(n).match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).map(Number);
const rng = s => () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const redraws = []; // called when the theme or width changes

// ---------- lists and tables ----------
document.querySelectorAll('[data-p]').forEach(u => u.innerHTML = PAPERS[u.dataset.p].map(([w, t, l, x]) => `<li>${w}: <a href="${l}">${t}</a>, ${x}</li>`).join(''));
$('abl').innerHTML = ABLATION.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('');
$('rd').innerHTML = READING.map(([t, l, x]) => `<li><h3><a href="${l}">${t}</a></h3>${x}</li>`).join('');
$('ideas').innerHTML = IDEAS.map(([t, a, b, c]) => `<div class="idea"><h3>${t}</h3><div><p>${a}</p><p>${b}</p><p><b>First step:</b> ${c}</p></div></div>`).join('');
const MARK = ['', 'Repeated', 'Smaller', 'One study'];
const table = f => $('res').innerHTML = RESULTS.filter(r => !f || r[4] == f).map(r => `<tr><td><a href="${r[1]}">${r[0]}</a></td><td>${r[2]}</td><td>${r[3]}</td><td><span class="k k${r[4]}">${MARK[r[4]]}</span></td><td>${r[5]}</td></tr>`).join('');
table('');
$('flt').onclick = e => { const b = e.target.closest('button'); if (!b) return; $('flt').querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); table(b.dataset.f); };
const bars = (id, rows, top, fmt = v => v) => $(id).innerHTML = rows.map(([n, v, m]) => `<div class="bar ${m ? 'm' : ''}"><span>${n}</span><i style="width:${100 * v / top}%"></i><b>${fmt(v)}</b></div>`).join('');
bars('poolbars', [['MorphPool, 12.6 M extra weights', .479, 1], ['Linear (strided convolution), 25.1 M', .434], ['Ordinary max-pooling, 12.6 M', .393]], .5, v => v.toFixed(3));
bars('pdebars', [['PDE network, Dice 0.822', 3.7, 1], ['Rotation-aware CNN, Dice 0.819', 114.4], ['Plain CNN, Dice 0.819', 129.4]], 130, v => v + 'k');
const pc = v => v.toFixed(1) + ' %';
bars('o16', [['Morphology, 12 directions', 13.2, 1], ['Reconstruction, limited', 15, 1], ['U-Net, large', 22.2], ['U-Net, small', 23]], 24, pc);
bars('o2k', [['U-Net, large', 9.6], ['Morphology, 12 directions', 11.8, 1], ['U-Net, small', 12], ['Reconstruction, limited', 13.8, 1]], 24, pc);

// ---------- pictures and morphology ----------
const shape = (kind, r) => { const o = []; for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) if (kind === 'square' || (kind === 'disc' ? x * x + y * y <= r * r + r * .6 : y === 0)) o.push([x, y]); return o; };
function rank(a, n, se, sign) { // sign 1 = dilation, -1 = erosion; pixels outside the picture are ignored
  const o = new Float32Array(n * n).fill(-9);
  for (const [dx, dy] of se) for (let y = Math.max(0, -dy); y < Math.min(n, n - dy); y++) for (let x = Math.max(0, -dx); x < Math.min(n, n - dx); x++) { const v = sign * a[(y + dy) * n + x + dx], i = y * n + x; if (v > o[i]) o[i] = v; }
  if (sign < 0) for (let i = 0; i < o.length; i++) o[i] = -o[i];
  return o;
}
const dil = (a, n, s) => rank(a, n, s, 1), ero = (a, n, s) => rank(a, n, s, -1), ope = (a, n, s) => dil(ero(a, n, s), n, s), clo = (a, n, s) => ero(dil(a, n, s), n, s);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const OPS = { dil, ero, ope, clo, bth: (a, n, s) => sub(clo(a, n, s), a), wth: (a, n, s) => sub(a, ope(a, n, s)), gra: (a, n, s) => sub(dil(a, n, s), ero(a, n, s)) };
const tmp = document.createElement('canvas');
function paint(cv, a, n, { lo = 0, hi = 1, tint } = {}) { // grey picture, optional tint(i) returns [r,g,b] or null
  tmp.width = tmp.height = n; const t = tmp.getContext('2d'), im = t.createImageData(n, n);
  for (let i = 0; i < n * n; i++) { const g = Math.max(0, Math.min(255, 255 * (a[i] - lo) / (hi - lo || 1))), c = tint && tint(i); im.data.set(c ? [...c, 255] : [g, g, g, 255], i * 4); }
  t.putImageData(im, 0, 0); const c = cv.getContext('2d'); c.imageSmoothingEnabled = false; c.drawImage(tmp, 0, 0, cv.width, cv.height); return c;
}
const spot = (a, n, x, y, r, v) => { for (let j = Math.ceil(y - r); j <= y + r; j++) for (let i = Math.ceil(x - r); i <= x + r; i++) if (i >= 0 && j >= 0 && i < n && j < n && (i - x) ** 2 + (j - y) ** 2 <= r * r) a[j * n + i] = v; };
function curve(a, n, p, r, v) { // quadratic curve through p = [x0,y0, cx,cy, x1,y1], radius goes from r[0] to r[1]
  for (let t = 0; t <= 1; t += 1 / (3 * n)) { const u = 1 - t; spot(a, n, u * u * p[0] + 2 * u * t * p[2] + t * t * p[4], u * u * p[1] + 2 * u * t * p[3] + t * t * p[5], r[0] + (r[1] - r[0]) * t, v); }
}
const N = 128, eye = (() => {
  const a = new Float32Array(N * N), q = rng(5);
  for (let i = 0; i < N * N; i++) { const x = i % N / N, y = (i / N | 0) / N; a[i] = .42 + .34 * Math.exp(-((x - .2) ** 2 + (y - .5) ** 2) * 3); }
  const v = new Float32Array(N * N);
  [[[-4, 66, 40, 20, 132, 22], [3.4, 2]], [[-4, 70, 50, 112, 132, 100], [3, 1.8]], [[-4, 60, 34, 58, 70, 4], [2.3, 1.2]], [[44, 35, 80, 60, 132, 58], [1.7, 1]], [[50, 95, 80, 76, 132, 78], [1.5, .9]], [[30, 88, 44, 116, 52, 132], [1.6, 1]], [[84, 24, 100, 40, 104, 60], [1.1, .8]], [[78, 101, 92, 112, 98, 132], [1.2, .8]]].forEach(([p, r]) => curve(v, N, p, r, 1));
  for (let i = 0; i < a.length; i++) a[i] += v[i] ? -.24 : 0;
  for (let k = 0; k < 9; k++) spot(a, N, 8 + q() * 112, 8 + q() * 112, .9 + q() * 1.2, .97);
  return a.map(v => v + (q() - .5) * .035);
})();

// ---------- animation loop: runs only what is on screen ----------
const anims = [];
const animate = (el, ms, step, button) => { const o = { el, ms, step, on: !still, seen: false, last: 0 }; anims.push(o); if (button) { const show = () => { button.textContent = o.on ? 'Pause' : 'Play'; button.setAttribute('aria-pressed', o.on); }; show(); button.onclick = () => { o.on = !o.on; show(); }; o.show = show; } seen.observe(el); return o; };
const seen = new IntersectionObserver(es => es.forEach(e => anims.forEach(a => { if (a.el === e.target) a.seen = e.isIntersecting; })));
const tick = t => { for (const a of anims) if (a.on && a.seen && t - a.last >= a.ms) { a.last = t; a.step(); } requestAnimationFrame(tick); };

// ---------- top picture ----------
{
  const CAP = { dil: 'Dilation takes the brightest value under the shape. Bright dots grow, dark vessels shrink or vanish.', ero: 'Erosion takes the darkest value under the shape. Dark vessels get thicker, bright dots vanish.', ope: 'Opening is erosion, then dilation. Bright dots smaller than the shape disappear.', clo: 'Closing is dilation, then erosion. Dark vessels narrower than the shape disappear.', bth: 'Black top-hat is the closing minus the input. Only the dark vessels remain; the uneven background is gone.', wth: 'White top-hat is the input minus the opening. Only the small bright dots remain.', gra: 'The gradient is dilation minus erosion. Only edges remain.' };
  let out, se, pos = 0, S = 512 / N;
  const calc = () => { const r = +$('hsz').value, op = $('hop').value; $('hszo').textContent = 2 * r + 1; se = shape($('hsh').value, r); const a = OPS[op](eye, N, se), top = Math.max(...a); out = 'bth wth gra'.includes(op) ? a.map(v => v / top) : a; $('hcap').textContent = CAP[op]; $('h2t').textContent = $('hop').selectedOptions[0].text; draw(); };
  const draw = () => {
    const y = pos / N | 0, x = pos % N, full = pos >= N * N, c = paint($('h1'), eye, N), f = rgb('field');
    paint($('h2'), out, N, { tint: i => full || i < pos ? null : f });
    if (!full) { c.fillStyle = 'rgba(255,212,0,.8)'; for (const [dx, dy] of se) c.fillRect((x + dx) * S, (y + dy) * S, S, S); c.fillStyle = '#111'; c.fillRect(x * S, y * S, S, S); }
  };
  let hold = 0; pos = still ? N * N : 0;
  const a = animate($('h1'), 30, () => { if (pos >= N * N) { if (++hold > 130) { hold = 0; pos = 0; } else if (hold > 1) return; } else pos = Math.min(N * N, pos + 71); draw(); }, $('hpl'));
  ['hop', 'hsh', 'hsz'].forEach(i => $(i).addEventListener('input', () => { hold = 2; pos = N * N; calc(); }));
  pos = still ? N * N : N * 78 + 60; calc(); redraws.push(draw);
}

// ---------- line drawings ----------
const line = (cv, h) => { const w = cv.clientWidth || 500, d = Math.min(2, devicePixelRatio || 1); cv.width = w * d; cv.height = h * d; cv.style.height = h + 'px'; const c = cv.getContext('2d'); c.scale(d, d); c.lineJoin = 'round'; c.font = '15px "Source Sans 3",sans-serif'; return [c, w]; };
const plot = (c, ys, X, Y, color, width) => { c.beginPath(); ys.forEach((v, i) => i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))); c.strokeStyle = color; c.lineWidth = width; c.stroke(); };
{
  const M = 120, sig = Array.from({ length: M }, (_, i) => .38 + .1 * Math.sin(i / 17) + (i > 22 && i < 26 ? .42 : 0) + (i > 48 && i < 70 ? .28 : 0) + (i > 90 && i < 94 ? -.27 : 0));
  let p = 0; const run = (r, f) => sig.map((_, i) => f(sig.slice(Math.max(0, i - r), i + r + 1)));
  const draw = () => {
    const [c, w] = line($('nc'), 330), r = +$('nw').value, X = i => 6 + i * (w - 12) / (M - 1), Y = v => 310 - v * 310; $('nwo').textContent = 2 * r + 1;
    const k = Math.round(p); c.fillStyle = col('se'); c.globalAlpha = .55; c.fillRect(X(k - r), 0, X(k + r) - X(k - r), 330); c.globalAlpha = 1;
    const cut = a => a.slice(0, k + 1);
    plot(c, sig, X, Y, col('ink'), 1.5);
    plot(c, cut(run(r, a => a.reduce((s, v) => s + v, 0) / a.length)), X, Y, col('grey'), 3); plot(c, cut(run(r, a => Math.max(...a))), X, Y, col('max'), 3); plot(c, cut(run(r, a => Math.min(...a))), X, Y, col('min'), 3);
  };
  p = still ? M - 1 : 74; const a = animate($('nc'), 60, () => { p = p >= M + 25 ? 0 : p + 1; if (p < M) draw(); }, $('npl')); $('nw').oninput = () => { p = M - 1; draw(); }; redraws.push(draw);
}

// ---------- share of each input in a maximum ----------
{
  let v = [.35, .62, .48, .9, .3, .84, .55, .7, .2], hard = false, seed = 3;
  const draw = () => {
    const [c, w] = line($('gc'), 300), b = +$('gb').value, m = Math.max(...v); let s = v.map(x => hard ? +(x === m) : Math.exp(b * (x - m))); const t = s.reduce((a, x) => a + x, 0); s = s.map(x => x / t);
    const out = s.reduce((a, x, i) => a + x * v[i], 0), q = w / 9, H = 235; $('gbo').textContent = hard ? '∞' : b; $('ghard').setAttribute('aria-pressed', hard);
    v.forEach((x, i) => { c.fillStyle = col('line'); c.fillRect(i * q + 3, H - x * 190, q - 6, x * 190); c.fillStyle = col('max'); c.fillRect(i * q + 3, H - x * 190 * s[i], q - 6, x * 190 * s[i]); c.fillStyle = col('ink'); c.textAlign = 'center'; c.fillText(Math.round(100 * s[i]) + (w > 420 ? ' %' : ''), i * q + q / 2, H + 20); });
    c.strokeStyle = col('ink'); c.lineWidth = 2; c.setLineDash([6, 5]); c.beginPath(); c.moveTo(0, H - out * 190); c.lineTo(w, H - out * 190); c.stroke(); c.setLineDash([]); c.textAlign = 'left'; c.fillText('output ' + out.toFixed(2), 4, H - out * 190 - 8); c.fillText('share of each input in the output (%)', 4, 290);
    const n = s.filter(x => x >= .05).length;
    $('gcap').textContent = hard ? `Exact maximum: output ${m.toFixed(2)}, one input holds 100 %. Only its weight learns in this step.` : `Grey bars are nine inputs plus their weights, red is how much of each enters the output. ${n} of 9 inputs have at least a 5 % share. The output is ${out.toFixed(2)}, the true maximum ${m.toFixed(2)}.`;
  };
  $('gb').oninput = () => { hard = false; draw(); }; $('ghard').onclick = () => { hard = !hard; draw(); }; $('gnew').onclick = () => { const q = rng(++seed); v = v.map(() => .15 + .8 * q()); draw(); }; redraws.push(draw);
}

// ---------- learning a structuring element ----------
{
  const n = 32, K = 7, R = 3, T = { disc: (x, y) => x * x + y * y <= 7, cross: (x, y) => !x && Math.abs(y) < 4 || !y && Math.abs(x) < 4, diag: (x, y) => x === y || x === y + 1, corner: (x, y) => !x && y <= 0 || !y && x >= 0 }; let q = rng(1), w, truth, errs, steps, x, y, o;
  const fwd = (img, ker, keep) => { const r = new Float32Array(n * n), win = new Int16Array(n * n).fill(-1); for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { let b = -99; for (let k = 0; k < 49; k++) { const a = i + k % K - R, c = j + (k / K | 0) - R; if (a < 0 || c < 0 || a >= n || c >= n) continue; const v = img[c * n + a] + ker[k]; if (v > b) { b = v; win[j * n + i] = k; } } r[j * n + i] = b; } return keep ? [r, win] : r; };
  const reset = () => { q = rng(1); const f = T[$('tsh').value]; truth = Float32Array.from({ length: 49 }, (_, k) => f(k % K - R, (k / K | 0) - R) ? 0 : -9); w = Float32Array.from({ length: 49 }, (_, k) => $('tin').value === 'full' ? 0 : k === 24 ? 0 : -2); errs = []; steps = 0; step(); draw(); };
  const step = () => { x = Float32Array.from({ length: n * n }, () => q() < .06 ? .5 + .5 * q() : .25 * q()); y = fwd(x, truth); const [r, win] = fwd(x, w, true); o = r; const g = new Float32Array(49), c = new Float32Array(49); let e = 0; for (let i = 0; i < n * n; i++) { const d = r[i] - y[i]; e += d * d; g[win[i]] += d; c[win[i]]++; } for (let k = 0; k < 49; k++) w[k] -= 2.5 * g[k] / (n * n); errs.push(Math.sqrt(e / n / n)); steps++; };
  const grid = (cv, k) => { const c = paint(cv, k, K, { lo: -.5, hi: 0 }); c.strokeStyle = 'rgba(128,128,128,.5)'; for (let i = 0; i <= K; i++) { const p = i * cv.width / K; c.beginPath(); c.moveTo(p, 0); c.lineTo(p, cv.width); c.moveTo(0, p); c.lineTo(cv.width, p); c.stroke(); } };
  const draw = () => { paint($('t1'), x, n); paint($('t2'), y, n); paint($('t3'), o, n); grid($('t4'), truth); grid($('t5'), w); const [c, W] = line($('t6'), $('t5').clientWidth || 180); const H = $('t5').clientWidth || 180; plot(c, errs.length > 1 ? errs : [errs[0], errs[0]], i => i * W / Math.max(119, errs.length - 1), v => H - 4 - v * (H - 12) / .5, col('max'), 2.5); c.strokeStyle = col('line'); c.lineWidth = 1; c.strokeRect(.5, .5, W - 1, H - 1); $('terr').textContent = `Error ${errs.at(-1).toFixed(3)}, step ${steps}`; };
  const a = animate($('t5'), 70, () => { if (steps < 400) { step(); draw(); } }, $('tgo')); reset(); if (still) { for (let i = 0; i < 300; i++) step(); }
  $('tre').onclick = () => { reset(); a.on = true; a.show(); }; $('tsh').oninput = $('tin').oninput = $('tre').onclick; redraws.push(draw);
}

// ---------- skip connection ----------
{
  let F = 'clo'; const se = shape('disc', 5), B = { clo: clo(eye, N, se), ope: ope(eye, N, se) }, sgn = v => (v < 0 ? '−' : '+');
  const draw = () => { const a = $('sa').value / 10, b = $('sb').value / 10; $('sao').textContent = a; $('sbo').textContent = b; const r = eye.map((v, i) => a * B[F][i] + b * v), s = [...r].sort((p, q) => p - q); paint($('s1'), eye, N); paint($('s2'), B[F], N); paint($('s3'), r, N, { lo: s[20], hi: Math.max(s[s.length - 20], s[20] + .02) }); $('s2t').textContent = `F(x), the ${F === 'clo' ? 'closing' : 'opening'}`; $('s3t').textContent = `${a}·F(x) ${sgn(b)} ${Math.abs(b)}·x`; };
  const bs = document.querySelectorAll('[data-s]'); bs.forEach(b => b.onclick = () => { bs.forEach(x => x.setAttribute('aria-pressed', x === b)); const [p, q, f] = b.dataset.s.split(','); $('sa').value = p * 10; $('sb').value = q * 10; F = f; draw(); });
  ['sa', 'sb'].forEach(i => $(i).oninput = () => { bs.forEach(x => x.setAttribute('aria-pressed', false)); draw(); }); draw();
}

// ---------- reconstruction ----------
{
  const n = 80, m = new Float32Array(n * n), sq = shape('disc', 1); [[[2, 62, 30, 58, 40, 30, 0], [2.6, 2]], [[40, 30, 48, 6, 78, 12], [2, 1.2]], [[36, 42, 60, 36, 70, 56], [1.7, 1]], [[20, 59, 30, 76, 48, 72], [1.6, 1]]].forEach(([p, r]) => curve(m, n, p, r, 1)); curve(m, n, [2, 14, 20, 26, 34, 6], [2.2, 1.2], 1); curve(m, n, [58, 78, 66, 66, 78, 72], [1.8, 1.2], 1);
  let a, b, t, hold; const start = () => { a = new Float32Array(n * n); b = a.slice(); for (const z of [a, b]) spot(z, n, 4, 62, 2, 1); for (let i = 0; i < a.length; i++) a[i] = Math.min(a[i], m[i]); t = 0; hold = 0; };
  const step = () => { const d = dil(a, n, sq).map((v, i) => Math.min(v, m[i])), moved = d.some((v, i) => v !== a[i]); a = d; if (moved) { b = dil(b, n, sq); t++; } return moved; };
  const draw = () => { const r = rgb('max'); paint($('r1'), m, n, { hi: 1.35, tint: i => a[i] ? r : null }); paint($('r2'), m, n, { hi: 1.35, tint: i => b[i] ? r.map(v => m[i] ? v : v * .55) : null }); $('rst').textContent = hold ? `Finished after ${t} steps` : `Step ${t}`; };
  start(); for (let i = 0; i < (still ? 500 : 30); i++) step(); if (still) hold = 1; animate($('r1'), 70, () => { if (hold) { if (++hold > 45) start(); } else if (!step()) hold = 1; draw(); }, $('rpl')); redraws.push(draw);
}

// ---------- tree filter on a signal ----------
{
  const M = 160, g = (i, c, s, h) => h * Math.exp(-(((i - c) / s) ** 2)), S = Array.from({ length: M }, (_, i) => Math.round(12 + g(i, 30, 13, 44) + g(i, 24, 1.8, 18) + g(i, 38, 1.6, 9) + g(i, 66, 2, 60) + g(i, 84, 1.8, 11) + g(i, 118, 20, 34) + g(i, 108, 2.2, 26) + g(i, 126, 5, 20) + g(i, 148, 1.6, 30)));
  const filt = (h, w) => { const o = new Array(M).fill(0); for (let l = 1; l <= 100; l++) for (let i = 0; i < M; i++) if (S[i] >= l) { let j = i, top = 0; while (j < M && S[j] >= l) top = Math.max(top, S[j++]); if (top - l >= h && j - i >= w || l === 1) for (let k = i; k < j; k++) o[k] = l; i = j; } return o; };
  const draw = () => { const [c, w] = line($('tr'), 330), o = filt(+$('trh').value, +$('tra').value), q = w / M, H = 322; $('trho').textContent = $('trh').value; $('trao').textContent = $('tra').value; for (let i = 0; i < M; i++) { c.fillStyle = col('max'); c.fillRect(i * q, H - S[i] * 4.1, q + .6, (S[i] - o[i]) * 4.1); c.fillStyle = col('ink'); c.fillRect(i * q, H - o[i] * 4.1, q + .6, o[i] * 4.1); } };
  $('trh').oninput = $('tra').oninput = draw; redraws.push(draw);
}

// ---------- watershed ----------
{
  const n = 96, C = [[34, 36, 21], [64, 44, 19], [44, 68, 19]], land = new Float32Array(n * n).fill(-1), order = new Float32Array(n * n).fill(9), lab = new Int8Array(n * n).fill(-1);
  for (let i = 0; i < n * n; i++) for (const [x, y, r] of C) land[i] = Math.max(land[i], 1 - Math.hypot(i % n - x, (i / n | 0) - y) / r);
  const heap = []; C.forEach(([x, y], k) => { const i = y * n + x; lab[i] = k; heap.push([1 - land[i], i]); });
  let lvl = 0; while (heap.length) { let b = 0; for (let i = 1; i < heap.length; i++) if (heap[i][0] < heap[b][0]) b = i; const [d, i] = heap.splice(b, 1)[0]; lvl = Math.max(lvl, d); order[i] = lvl; for (const j of [i - 1, i + 1, i - n, i + n]) if (land[j] > 0 && lab[j] < 0) { lab[j] = lab[i]; heap.push([1 - land[j], j]); } }
  const edge = i => lab[i] >= 0 && [i + 1, i + n].some(j => lab[j] >= 0 && lab[j] !== lab[i]);
  const draw = () => { const t = $('wl').value / 100, c = [rgb('max'), rgb('min'), [226, 178, 0]]; $('wlo').textContent = $('wl').value; paint($('w1'), land, n, { lo: -.25, hi: 1 }); paint($('w2'), land, n, { lo: -.25, hi: 3, tint: i => order[i] <= t ? edge(i) ? [255, 255, 255] : c[lab[i]] : null }); };
  $('wl').value = 100; let hold = 0; const a = animate($('w1'), 60, () => { const v = +$('wl').value; if (v >= 100) { if (++hold > 40) { hold = 0; $('wl').value = 0; } else return; } else $('wl').value = v + 2; draw(); }, $('wpl')); $('wl').value = still ? 100 : 60; $('wl').oninput = () => { a.on = false; a.show(); draw(); }; redraws.push(draw);
}

// ---------- soft skeleton and clDice ----------
{
  const n = 100, sq = shape('square', 1), plus = shape('disc', 1), THICK = [[[-4, 50, 40, 30, 104, 40], [5.5, 4.5]]], THIN = [[[30, 40, 34, 16, 60, -3], [1.4, 1]], [[62, 36, 80, 14, 103, 12], [1.4, 1]], [[20, 44, 34, 70, 30, 103], [1.4, 1]], [[50, 38, 60, 70, 103, 74], [1.5, 1]], [[52, 58, 56, 80, 70, 103], [1.2, 1]]];
  const make = keep => { const a = new Float32Array(n * n); THICK.forEach(([p, r]) => curve(a, n, p, r, 1)); THIN.forEach(([p, r]) => { const k = Math.floor(keep * 3 * n); for (let s = 0; s <= k; s++) { const t = s / (3 * n), u = 1 - t; spot(a, n, u * u * p[0] + 2 * u * t * p[2] + t * t * p[4], u * u * p[1] + 2 * u * t * p[3] + t * t * p[5], r[0] + (r[1] - r[0]) * t, keep > 0 ? 1 : 0); } }); return a; };
  const skel = (a, at = 99) => { let s = sub(a, ope(a, n, plus)).map(v => Math.max(0, v)), e = a; for (let k = 0; k < Math.min(at, 9); k++) { e = ero(e, n, plus); const d = sub(e, ope(e, n, plus)).map(v => Math.max(0, v)); s = s.map((v, i) => v + Math.max(0, d[i] - v * d[i])); } return [s, e]; };
  const sum = a => a.reduce((p, v) => p + v, 0), dot = (a, b) => a.reduce((p, v, i) => p + v * b[i], 0), f = v => v.toFixed(2);
  const Y = make(1), SY = skel(Y)[0]; let P, SP, k = 0;
  const calc = () => { const miss = $('lt').value / 100, w = +$('lw').value; $('lto').textContent = $('lt').value + ' %'; $('lwo').textContent = w; P = make(1 - miss); if (miss === 1) { P = new Float32Array(n * n); THICK.forEach(([p, r]) => curve(P, n, p, r, 1)); } for (let i = 0; i < w; i++) P = dil(P, n, plus); SP = skel(P)[0]; const dice = 2 * dot(P, Y) / (sum(P) + sum(Y)), pr = dot(SP, Y) / sum(SP), se = dot(SY, P) / sum(SY); bars('lossbars', [['Dice', dice], ['clDice', 2 * pr * se / (pr + se), 1]], 1, f); };
  const draw = () => { const r = rgb('max'), show = (id, a, s) => paint($(id), a, n, { hi: 1.5, tint: i => s[i] > .5 ? r : null }); show('l1', Y, SY); show('l2', P, SP); const [s, e] = skel(P, k); show('l3', e, s); $('l3t').textContent = `Peeling, erosion ${k}`; };
  calc(); if (still) k = 6; animate($('l1'), 700, () => { k = k > 7 ? 0 : k + 1; draw(); }); ['lt', 'lw'].forEach(i => $(i).oninput = () => { calc(); draw(); }); redraws.push(draw);
}

const all = () => redraws.forEach(f => f());
let wide = 0; const size = new ResizeObserver(() => { if (innerWidth !== wide) { wide = innerWidth; all(); } }); size.observe(document.body);
const theme = new MutationObserver(all); theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', all); document.fonts?.ready.then(all);
all(); requestAnimationFrame(tick);
}
