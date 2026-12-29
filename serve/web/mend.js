"use strict";
// Changes to a finished song, in the browser: the tools behind the waveform (wave.js) and behind the chat model's edit_song. A sound is { rate, ch: [Float32Array, ...] }.
// Every edit gives a new sound and leaves the old one as it was. Outside the chosen part all samples stay the same; its edges are blended over EDGE seconds.
// The click filter is that of src/declick_ace.hpp, in the same numbers.
const Mend = (() => {
  const EDGE = 0.01, HALF = 31, ORDER = 40, SIDE = 960;
  const length = s => s.ch[0].length / s.rate, clone = s => ({ rate: s.rate, ch: s.ch.map(c => c.slice()) });

  // ---------------------------------------------------------------- clicks
  function highs(x, rate) {  // what lies above 9.5 kHz
    const f = Math.min(9500 / rate, 0.45), k = new Float64Array(HALF + 1); let sum = 0;
    for (let i = 0; i <= HALF; i++) { const w = 0.42 + 0.5 * Math.cos(Math.PI * i / (HALF + 1)) + 0.08 * Math.cos(2 * Math.PI * i / (HALF + 1)); k[i] = (i ? Math.sin(2 * Math.PI * f * i) / (Math.PI * i) : 2 * f) * w; sum += i ? 2 * k[i] : k[i]; }
    for (let i = 0; i <= HALF; i++) k[i] = (i ? 0 : 1) - k[i] / sum; const h = new Float32Array(x.length);
    for (let t = HALF; t + HALF < x.length; t++) { let s = k[0] * x[t]; for (let i = 1; i <= HALF; i++) s += k[i] * (x[t - i] + x[t + i]); h[t] = s; } return h;
  }
  function spots(x, rate, over) {
    const h = highs(x, rate), w = Math.floor(rate / 2000), m = Math.floor(h.length / w), e = new Float32Array(m), out = [];
    for (let i = 0; i < m; i++) { let s = 0; for (let k = 0; k < w; k++) s += h[i * w + k] ** 2; e[i] = Math.sqrt(s / w) + 2e-5; }
    const top = (a, b) => { let s = 0; for (let i = a; i < b; i++) s = Math.max(s, Math.abs(h[i])); return s; };
    for (let i = 25; i + 25 < m; i++) {
      let side = 0; for (let k = 4; k <= 24; k++) side = Math.max(side, e[i - k], e[i + k]); if (e[i] <= over * side || (out.length && i * w < out.at(-1)[1] + w)) continue;
      let p = (i - 3) * w; for (let k = p; k < (i + 4) * w; k++) if (Math.abs(h[k]) > Math.abs(h[p])) p = k;
      const least = Math.max(0.08 * Math.abs(h[p]), Math.min(3, over * 0.7) * side); let u = p, v = p; while (u > p - 48 && top(u - 8, u) > least) u -= 4; while (v < p + 48 && top(v + 1, v + 9) > least) v += 4; out.push([u - 6, v + 7]);
    }
    return out;
  }
  function solve(a, b, n, little) {  // a symmetric, positive matrix of n x n
    let t = 0; for (let i = 0; i < n; i++) t = Math.max(t, a[i * n + i]); for (let i = 0; i < n; i++) a[i * n + i] += t * little + 1e-30;
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = a[i * n + j]; for (let k = 0; k < j; k++) s -= a[i * n + k] * a[j * n + k]; a[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-30)) : s / a[j * n + j]; }
    for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) b[i] -= a[i * n + k] * b[k]; b[i] /= a[i * n + i]; } for (let i = n; i-- > 0;) { for (let k = i + 1; k < n; k++) b[i] -= a[k * n + i] * b[k]; b[i] /= a[i * n + i]; } return b;
  }
  function again(x, from, to) {  // the samples from .. to once more, from the sound on both sides
    const lo = Math.max(0, from - SIDE), s = Float64Array.from(x.subarray(lo, Math.min(x.length, to + SIDE))), n = s.length, i = from - lo, j = to - lo, m = j - i; for (let k = i; k < j; k++) s[k] = s[i - 1] + (s[j] - s[i - 1]) * (k - i + 1) / (m + 1);
    for (let turn = 0; turn < 3; turn++) {
      const a = new Float64Array(ORDER * ORDER), b = new Float64Array(ORDER), e = new Float64Array(ORDER + 1); for (let k = ORDER; k < n; k++) { if (k >= i && k - ORDER < j) continue; for (let p = 0; p < ORDER; p++) { b[p] += s[k] * s[k - 1 - p]; for (let q = 0; q <= p; q++) a[p * ORDER + q] += s[k - 1 - p] * s[k - 1 - q]; } }
      solve(a, b, ORDER, 1e-9); e[0] = 1; for (let p = 0; p < ORDER; p++) e[p + 1] = -b[p]; const g = new Float64Array(m * m), r = new Float64Array(m);
      for (let k = i; k < Math.min(j + ORDER, n); k++) { let known = 0; for (let l = 0; l <= ORDER; l++) { const p = k - l; if (p >= 0 && (p < i || p >= j)) known += e[l] * s[p]; } for (let l = 0; l <= ORDER; l++) { const p = k - l - i; if (p < 0 || p >= m) continue; r[p] -= e[l] * known; for (let o = 0; o <= ORDER; o++) { const q = k - o - i; if (q >= 0 && q < m) g[p * m + q] += e[l] * e[o]; } } }
      s.set(solve(g, r, m, 1e-12), i);
    }
    return s.subarray(i, j);
  }
  // Where clicks are, in seconds. over: how far a spike has to stand out; 4.5 is what the engine uses, less finds more.
  function clicks(s, over = 4.5) { const at = s.ch.flatMap(c => spots(c, s.rate, over)).map(v => v[0] / s.rate).sort((a, b) => a - b); return at.filter((v, i) => !i || v - at[i - 1] >= 0.005); }

  // ---------------------------------------------------------------- tone: second-order filters after Robert Bristow-Johnson's cookbook
  function biquad(x, rate, kind, hz, db = 0) {
    const w = 2 * Math.PI * Math.min(hz, rate * 0.45) / rate, c = Math.cos(w), q = Math.sin(w) / Math.SQRT2, A = 10 ** (db / 40), r = 2 * Math.sqrt(A) * q; let b, a;
    if (kind === "above") { b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + q, -2 * c, 1 - q]; } else if (kind === "below") { b = [(1 - c) / 2, 1 - c, (1 - c) / 2]; a = [1 + q, -2 * c, 1 - q]; }
    else { const f = kind === "bass" ? 1 : -1; b = [A * (A + 1 - f * (A - 1) * c + r), f * 2 * A * (A - 1 - f * (A + 1) * c), A * (A + 1 - f * (A - 1) * c - r)]; a = [A + 1 + f * (A - 1) * c + r, -f * 2 * (A - 1 + f * (A + 1) * c), A + 1 + f * (A - 1) * c - r]; }
    const o = new Float32Array(x.length), [b0, b1, b2] = b.map(v => v / a[0]), a1 = a[1] / a[0], a2 = a[2] / a[0]; let p = 0, z = 0; for (let i = 0; i < x.length; i++) { const v = b0 * x[i] + p; p = b1 * x[i] - a1 * v + z; z = b2 * x[i] - a2 * v; o[i] = v; } return o;
  }

  // ---------------------------------------------------------------- the edits. amount: what it means and its limits; ch(x, amount, rate): a changed copy of a whole part
  const gain = db => 10 ** (db / 20), ramp = up => x => x.map((v, i) => { const t = (i + 0.5) / x.length; return v * Math.sin((up ? t : 1 - t) * Math.PI / 2); });
  const EDITS = {
    clicks: { name: "Remove clicks", amount: ["How thorough", 1, 5, 3] },
    volume: { name: "Volume", amount: ["dB", -30, 12, -6], ch: (x, a) => x.map(v => v * gain(a)) },
    bass: { name: "Bass", amount: ["dB", -18, 12, 4], ch: (x, a, r) => biquad(x, r, "bass", 180, a) },
    treble: { name: "Treble", amount: ["dB", -18, 12, -4], ch: (x, a, r) => biquad(x, r, "treble", 5000, a) },
    soften: { name: "Cut hiss above", amount: ["Hz", 2000, 18000, 9000], ch: (x, a, r) => biquad(biquad(x, r, "below", a), r, "below", a) },
    rumble: { name: "Cut rumble below", amount: ["Hz", 20, 400, 60], ch: (x, a, r) => biquad(biquad(x, r, "above", a), r, "above", a) },
    fade_in: { name: "Fade in", exact: true, ch: ramp(true) },
    fade_out: { name: "Fade out", exact: true, ch: ramp(false) },
    silence: { name: "Silence", ch: x => new Float32Array(x.length) },
    cut: { name: "Cut out" },
    keep: { name: "Keep only this" },
  };
  // One edit from second `from` to second `to`. Returns { sound, note }: note says what happened. Throws an Error with a text for people if it cannot be done.
  function edit(s, what, from = 0, to = length(s), amount) {
    const E = Object.hasOwn(EDITS, what) && EDITS[what], n = s.ch[0].length, whole = length(s); if (!E) throw new Error(`There is no edit called ${what}. Possible: ${Object.keys(EDITS).join(", ")}.`);
    from = Number(from); to = Number(to); if (!Number.isFinite(from) || !Number.isFinite(to) || from < 0 || from >= whole || to <= from) throw new Error(`The part must lie inside the song, from 0 to ${whole.toFixed(2)} seconds, and end after it starts.`);
    const a = Math.round(from * s.rate), b = Math.min(n, Math.round(to * s.rate)); if (b - a < 48) throw new Error("The part is too short.");
    if (E.amount) { const [unit, lo, hi, usual] = E.amount; amount = amount === undefined || amount === null || amount === "" ? usual : Number(amount); if (!Number.isFinite(amount) || amount < lo || amount > hi) throw new Error(`${E.name}: the amount goes from ${lo} to ${hi}${unit.length < 4 ? " " + unit : ""}.`); }
    const span = `${from.toFixed(2)} to ${(b / s.rate).toFixed(2)} s`, edge = Math.min(Math.round(EDGE * s.rate), Math.floor((b - a) / 2));
    if (what === "clicks") {
      const o = clone(s), lo = Math.max(0, a - 2400), hi = Math.min(n, b + 2400), over = [9, 6, 4.5, 3, 2.2][Math.round(amount) - 1]; let samples = 0; const found = [];
      o.ch.forEach((c, i) => { for (let turn = 0, more = true; more && turn < 3; turn++) { more = false; const x = c.slice(lo, hi); for (const [u, v] of spots(x, s.rate, over)) if (lo + u >= a && lo + v <= b) { const y = again(x, u, v); if (!y.every(Number.isFinite)) continue; o.ch[i].set(y, lo + u); samples += v - u; more = true; found.push((lo + u) / s.rate); } } });  // again, because of two close together the smaller one is seen only when the larger is gone
      const at = found.sort((x, y) => x - y).filter((v, i, l) => !i || v - l[i - 1] >= 0.005); return { sound: o, at, note: at.length ? `${at.length} ${at.length === 1 ? "click" : "clicks"} removed, ${samples} samples drawn again` : "No clicks found here" };
    }
    if (what === "cut" || what === "keep") {
      if (what === "keep") return { sound: { rate: s.rate, ch: s.ch.map(c => { const x = c.slice(a, b); for (let i = 0; i < edge; i++) { if (a) x[i] *= (i + .5) / edge; if (b < n) x[x.length - 1 - i] *= (i + .5) / edge; } return x; }) }, note: `Kept ${span}` };
      if (n - (b - a) < s.rate) throw new Error("At least a second of the song must stay."); const x = Math.min(Math.round(.02 * s.rate), a, n - b);  // the two ends are blended over 20 ms
      return { sound: { rate: s.rate, ch: s.ch.map(c => { const o = new Float32Array(n - (b - a) - x); o.set(c.subarray(0, a)); o.set(c.subarray(b), a - x); for (let i = 0; i < x; i++) { const t = (i + .5) / x; o[a - x + i] = c[a - x + i] * (1 - t) + c[b + i] * t; } return o; }) }, note: `Cut out ${span}` };
    }
    const o = clone(s), run = Math.min(a, Math.round(.25 * s.rate));  // filters start a little earlier, so that they have settled where the part begins
    s.ch.forEach((c, i) => { const y = E.exact ? E.ch(c.slice(a, b), amount, s.rate) : E.ch(c.slice(a - run, b), amount, s.rate).subarray(run), d = o.ch[i]; for (let k = 0; k < b - a; k++) { let t = 1; if (!E.exact) { if (a && k < edge) t = (k + .5) / edge; if (b < n && b - a - 1 - k < edge) t = Math.min(t, (b - a - k - .5) / edge); } d[a + k] = c[a + k] * (1 - t) + y[k] * t; } });
    let peak = 0; for (const c of o.ch) for (let i = a; i < b; i++) peak = Math.max(peak, Math.abs(c[i])); let low = "";
    if (peak > 1) { const f = 0.891 / peak; for (const c of o.ch) for (let i = 0; i < n; i++) c[i] *= f; low = `, and the whole song made ${(-20 * Math.log10(f)).toFixed(1)} dB quieter so that nothing distorts`; }
    return { sound: o, note: `${E.name}${E.amount ? ` ${amount} ${E.amount[0]}` : ""}, ${span}${low}` };
  }

  // What can be measured, for a reader that cannot hear: the length, loudness in up to 60 steps, silent parts, clicks
  function report(s) {
    const n = s.ch[0].length, whole = length(s), step = Math.max(1, Math.ceil(whole / 60)), w = step * s.rate, loud = [], db = v => Math.round(20 * Math.log10(v + 1e-6)); let peak = 0; for (const c of s.ch) for (const v of c) peak = Math.max(peak, Math.abs(v));
    const hs = s.ch.map(c => highs(c, s.rate)), high = [], power = (list, a) => { let e = 0, m = 0; for (const c of list) for (let i = a; i < Math.min(n, a + w); i++) { e += c[i] ** 2; m++; } return db(Math.sqrt(e / m)); }; for (let a = 0; a < n; a += w) { loud.push(power(s.ch, a)); high.push(power(hs, a)); }
    const c = clicks(s), quiet = loud.map((v, i) => v < -55 ? i * step : -1).filter(v => v >= 0);
    return { seconds: Number(whole.toFixed(2)), peak_db: Number((20 * Math.log10(peak + 1e-9)).toFixed(1)), step_seconds: step, loudness_db: loud, above_9500_hz_db: high, nearly_silent_from_second: quiet, clicks_at: c.slice(0, 60).map(v => Number(v.toFixed(3))), clicks: c.length };
  }
  function wav(s) {
    const n = s.ch[0].length, k = s.ch.length, d = new DataView(new ArrayBuffer(44 + n * k * 2)), text = (at, t) => [...t].forEach((c, i) => d.setUint8(at + i, c.charCodeAt(0))); text(0, "RIFF"); d.setUint32(4, 36 + n * k * 2, true); text(8, "WAVEfmt "); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, k, true); d.setUint32(24, s.rate, true); d.setUint32(28, s.rate * k * 2, true); d.setUint16(32, k * 2, true); d.setUint16(34, 16, true); text(36, "data"); d.setUint32(40, n * k * 2, true);
    const p = new Int16Array(d.buffer, 44); for (let i = 0; i < n; i++) for (let c = 0; c < k; c++) p[i * k + c] = Math.round(Math.max(-1, Math.min(1, s.ch[c][i])) * 32767); return new Blob([d.buffer], { type: "audio/wav" });
  }
  return { EDITS, edit, clicks, report, wav, length };
})();
if (typeof module !== "undefined") module.exports = Mend;
