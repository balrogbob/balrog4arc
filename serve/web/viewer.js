"use strict";
// Shows .glb files as solids.py writes them: colour, roughness, metal, occlusion and relief. One hidden WebGL canvas draws for all views on the page, as browsers allow only a few of them.
const Viewer = (() => {
  const V = `#version 300 es
  layout(location=0) in vec3 at; layout(location=1) in vec3 normal; layout(location=2) in vec4 tangent; layout(location=3) in vec2 uv;
  uniform mat4 look; out vec3 P, N; out vec4 T; out vec2 U; void main() { P = at; N = normal; T = tangent; U = uv; gl_Position = look * vec4(at, 1.); }`;
  const F = `#version 300 es
  precision highp float; in vec3 P, N; in vec4 T; in vec2 U; out vec4 o; uniform sampler2D colour, rough, relief; uniform vec3 eye, right, up; uniform int mode; uniform bool bumps;
  vec3 light(vec3 n, vec3 v, vec3 l, vec3 c, vec3 base, vec3 f0, float a, float metal) {
    float nl = max(dot(n, l), 0.); if (nl <= 0.) return vec3(0); vec3 h = normalize(l + v); float nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.), a2 = a * a, d = nh * nh * (a2 - 1.) + 1.;
    vec3 f = f0 + (1. - f0) * pow(1. - max(dot(v, h), 0.), 5.); float g = .5 / (nl * sqrt(nv * nv * (1. - a2) + a2) + nv * sqrt(nl * nl * (1. - a2) + a2)); return ((1. - f) * (1. - metal) * base / 3.1416 + f * g * a2 / (3.1416 * d * d)) * nl * c; }
  void main() {
    if (mode == 2) { o = vec4(.06, .72, .5, 1.); return; }
    vec3 n = normalize(N), v = normalize(eye - P); if (bumps) { vec3 t = normalize(T.xyz - n * dot(n, T.xyz)), m = texture(relief, U).xyz * 2. - 1.; n = normalize(m.x * t + m.y * cross(n, t) * T.w + m.z * n); } if (dot(n, v) < 0.) n = normalize(n - v * dot(n, v) * 1.01);
    vec3 base = mode == 1 ? vec3(.5) : texture(colour, U).rgb; float r = mode == 1 ? .55 : max(.06, texture(rough, U).g), metal = mode == 1 ? 0. : texture(rough, U).b; vec3 f0 = mix(vec3(.04), base, metal), ahead = cross(up, right), c = vec3(0);
    c += light(n, v, normalize(-ahead * .8 + up * .7 + right * .6), vec3(2.9), base, f0, r * r, metal); c += light(n, v, normalize(-ahead * .5 - right + up * .1), vec3(1.1, 1.15, 1.25), base, f0, r * r, metal); c += light(n, v, normalize(ahead + up * .6), vec3(1.2), base, f0, r * r, metal);
    vec3 q = reflect(-v, n); float sky = smoothstep(-.3 - r, .3 + r, q.y), shade = bumps ? texture(rough, U).r : 1.; c += shade * (base * (1. - metal) * mix(.2, .42, n.y * .5 + .5) + (f0 + (max(vec3(1. - r), f0) - f0) * pow(1. - max(dot(n, v), 0.), 5.)) * mix(.12, .85, sky));
    c = c / (1. + max(max(c.r, c.g), c.b) * .18) * 1.1; o = vec4(pow(clamp(c, 0., 1.), vec3(1. / 2.2)), 1.); }`;
  let gl = null, page = null, prog = null, at = {}; const cards = new Map(), views = new Set();  // cards: what is on the graphics card, by address
  function start() {
    if (gl && !gl.isContextLost()) return; page = document.createElement("canvas"); gl = page.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true }); cards.clear(); if (!gl) throw new Error("this browser has no WebGL 2, so it cannot show 3D models. They can still be downloaded.");
    prog = gl.createProgram(); for (const [kind, text] of [[gl.VERTEX_SHADER, V], [gl.FRAGMENT_SHADER, F]]) { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(prog, s); }
    gl.linkProgram(prog); gl.useProgram(prog); for (const n of ["look", "eye", "right", "up", "mode", "bumps", "colour", "rough", "relief"]) at[n] = gl.getUniformLocation(prog, n); gl.uniform1i(at.colour, 0); gl.uniform1i(at.rough, 1); gl.uniform1i(at.relief, 2); gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE);  // The meshes are closed. Where a wall is thinner than a triangle is flat, its inner side reaches through: unseen this way, as in engines and other viewers
    gl.clearColor(0, 0, 0, 0);
  }
  async function parse(b) {
    const d = new DataView(b), n = d.getUint32(12, true), g = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 20, n))), raw = i => { const v = g.bufferViews[i]; return new Uint8Array(b, 28 + n + (v.byteOffset || 0), v.byteLength); }, p = g.meshes[0].primitives[0], a = i => g.accessors[i];
    const maps = await Promise.all(g.images.map(i => createImageBitmap(new Blob([raw(i.bufferView)], { type: i.mimeType }), { colorSpaceConversion: "none", premultiplyAlpha: "none" }))), t = a(p.indices);
    return { arrays: ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"].map(k => raw(a(p.attributes[k]).bufferView)), index: raw(t.bufferView), wide: t.componentType === 5125, count: t.count, maps, min: a(p.attributes.POSITION).min, max: a(p.attributes.POSITION).max };
  }
  function put(m) {
    const o = { count: m.count, type: m.wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, all: gl.createVertexArray(), lines: gl.createVertexArray(), buffers: [], maps: [], min: m.min, max: m.max }, buffer = (kind, data) => { const b = gl.createBuffer(); gl.bindBuffer(kind, b); gl.bufferData(kind, data, gl.STATIC_DRAW); o.buffers.push(b); return b; };
    gl.bindVertexArray(o.all); const parts = m.arrays.map((a, i) => { const b = buffer(gl.ARRAY_BUFFER, a); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, [3, 3, 4, 2][i], gl.FLOAT, false, 0, 0); return b; }); buffer(gl.ELEMENT_ARRAY_BUFFER, m.index);
    const t = m.wide ? new Uint32Array(m.index.slice().buffer) : new Uint16Array(m.index.slice().buffer), l = new Uint32Array(t.length * 2); let k = 0; for (let i = 0; i < t.length; i += 3) for (const [a, b] of [[t[i], t[i + 1]], [t[i + 1], t[i + 2]], [t[i + 2], t[i]]]) { l[k++] = a; l[k++] = b; }
    gl.bindVertexArray(o.lines); gl.bindBuffer(gl.ARRAY_BUFFER, parts[0]); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0); buffer(gl.ELEMENT_ARRAY_BUFFER, l); gl.bindVertexArray(null);
    m.maps.forEach((p, i) => { const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, i ? gl.RGBA8 : gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, p); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); p.close(); o.maps.push(x); }); return o;
  }
  const coming = new Map();
  async function load(url) {
    start(); if (cards.has(url)) { const o = cards.get(url); cards.delete(url); cards.set(url, o); return o; } if (coming.has(url)) return coming.get(url);
    const p = (async () => {
      const r = await fetch(url, { headers: headers() }); if (!r.ok) { const v = await r.json().catch(() => ({})); throw Object.assign(new Error(v.error?.message || "HTTP " + r.status), { code: v.error?.code }); }
      const m = await parse(await r.arrayBuffer()); start(); const o = put(m); cards.set(url, o); if (cards.size > 4) { const [old, x] = cards.entries().next().value; cards.delete(old); x.buffers.forEach(b => gl.deleteBuffer(b)); x.maps.forEach(t => gl.deleteTexture(t)); gl.deleteVertexArray(x.all); gl.deleteVertexArray(x.lines); } return o;
    })().finally(() => coming.delete(url)); coming.set(url, p); return p;
  }
  const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };
  function render(o, w, h, s) {  // s: turn, tilt, zoom, x, y, mode, bumps
    if (page.width < w || page.height < h) { page.width = Math.max(page.width, w); page.height = Math.max(page.height, h); } gl.viewport(0, 0, w, h); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const mid = o.min.map((v, i) => (v + o.max[i]) / 2), size = Math.hypot(...o.max.map((v, i) => v - o.min[i])) || 1, f = 1 / Math.tan(0.28), far = size * 0.56 * f / s.zoom * Math.max(1, h / w), [st, ct, sp, cp] = [Math.sin(s.turn), Math.cos(s.turn), Math.sin(s.tilt), Math.cos(s.tilt)];
    const back = [st * cp, sp, ct * cp], right = [ct, 0, -st], up = [-st * sp, cp, -ct * sp], c = mid.map((v, i) => v - right[i] * s.x * size - up[i] * s.y * size), eye = c.map((v, i) => v + back[i] * far), dot = v => -(v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2]), near = Math.max(far - size, size * 0.004), end = far + size;
    gl.uniformMatrix4fv(at.look, false, mul([f * h / w, 0, 0, 0, 0, f, 0, 0, 0, 0, (end + near) / (near - end), -1, 0, 0, 2 * end * near / (near - end), 0], [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, dot(right), dot(up), dot(back), 1]));
    gl.uniform3fv(at.eye, eye); gl.uniform3fv(at.right, right); gl.uniform3fv(at.up, up); gl.uniform1i(at.bumps, s.bumps ? 1 : 0); o.maps.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    gl.uniform1i(at.mode, s.mode ? 1 : 0); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); gl.bindVertexArray(o.all); gl.drawElements(gl.TRIANGLES, o.count, o.type, 0); gl.disable(gl.POLYGON_OFFSET_FILL);
    if (s.mode === 2) { gl.uniform1i(at.mode, 2); gl.bindVertexArray(o.lines); gl.drawElements(gl.LINES, o.count * 2, gl.UNSIGNED_INT, 0); } gl.bindVertexArray(null);
  }
  const FRONT = { turn: 0.5, tilt: 0.18, zoom: 1, x: 0, y: 0 };
  function show(url, label) {  // a view that can be turned, with its buttons. .stop() when it is no longer needed
    const box = el("div", "solid"), c = el("canvas"), bar = el("div", "row"), note = el("p", "muted small", "Loading the 3D model…"), s = { ...FRONT, mode: 0, bumps: true }, P = new Map(); let due = 0, last = [], shown = false;
    c.tabIndex = 0; c.setAttribute("role", "img"); c.setAttribute("aria-label", (label || "3D model") + ". Turn it with the arrow keys, zoom with + and -."); c.title = "Drag to turn, scroll to zoom, drag with the right button or two fingers to move";
    const way = el("select", "btn"); way.append(pick("0", "Colours"), pick("1", "Surface only"), pick("2", "Triangles")); way.setAttribute("aria-label", "Show"); way.onchange = () => { s.mode = Number(way.value); ask(); };
    const l = el("label", "check"), bumps = el("input"); bumps.type = "checkbox"; bumps.checked = true; bumps.onchange = () => { s.bumps = bumps.checked; ask(); }; l.append(bumps, " Relief and shading"); l.title = "The relief map gives the triangles the fine detail that they are too few to have, and the occlusion map darkens folds. Without it you see the bare triangles.";
    const home = el("button", "btn", "Front"); home.type = "button"; home.onclick = () => { Object.assign(s, FRONT, { turn: 0, tilt: 0 }); ask(); }; bar.append(way, l, home); box.append(c, note, bar); bar.hidden = true;
    async function draw() {
      due = 0; if (!c.isConnected || !c.clientWidth) return; const k = Math.min(2, devicePixelRatio), w = Math.round(c.clientWidth * k), h = Math.round(c.clientHeight * k);
      try { const o = await load(url); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } render(o, w, h, s); const g = c.getContext("2d"); g.clearRect(0, 0, w, h); g.drawImage(page, 0, page.height - h, w, h, 0, 0, w, h); shown = true; note.hidden = true; bar.hidden = false; }
      catch (e) { note.hidden = false; note.textContent = e.code === "make_again" ? "This version is being built again." : "This 3D model cannot be shown: " + (e instanceof TypeError ? "the server cannot be reached." : e.message); view.failed?.(e); }
    }
    const ask = () => { due ||= requestAnimationFrame(draw); }, sizes = new ResizeObserver(ask); sizes.observe(c);
    c.oncontextmenu = e => e.preventDefault(); c.addEventListener("wheel", e => { if (!shown || !(e.ctrlKey || document.activeElement === c)) return; e.preventDefault(); s.zoom = Math.min(20, Math.max(0.4, s.zoom * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)))); ask(); }, { passive: false });
    c.onpointerdown = e => { P.set(e.pointerId, [e.clientX, e.clientY]); c.setPointerCapture(e.pointerId); c.focus({ preventScroll: true }); }; c.onpointerup = c.onpointercancel = e => P.delete(e.pointerId);
    c.onpointermove = e => {
      const was = P.get(e.pointerId); if (!was) return; const now = [e.clientX, e.clientY], dx = now[0] - was[0], dy = now[1] - was[1], other = [...P].find(([i]) => i !== e.pointerId)?.[1], move = k => { s.x += dx * k / c.clientHeight / s.zoom; s.y -= dy * k / c.clientHeight / s.zoom; }; P.set(e.pointerId, now);
      if (other) { const d = p => Math.hypot(p[0] - other[0], p[1] - other[1]); if (d(was) > 0) s.zoom = Math.min(20, Math.max(0.4, s.zoom * d(now) / d(was))); move(0.55); } else if (e.buttons & 6 || e.shiftKey) move(1.1); else { s.turn -= dx * 0.01; s.tilt = Math.min(1.55, Math.max(-1.55, s.tilt + dy * 0.01)); } ask(); };
    c.onkeydown = e => { const f = { ArrowLeft: () => { s.turn += 0.15; }, ArrowRight: () => { s.turn -= 0.15; }, ArrowUp: () => { s.tilt = Math.min(1.55, s.tilt + 0.15); }, ArrowDown: () => { s.tilt = Math.max(-1.55, s.tilt - 0.15); }, "+": () => { s.zoom = Math.min(20, s.zoom * 1.2); }, "=": () => { s.zoom = Math.min(20, s.zoom * 1.2); }, "-": () => { s.zoom = Math.max(0.4, s.zoom / 1.2); }, 0: () => Object.assign(s, FRONT) }[e.key]; if (f && !e.ctrlKey && !e.metaKey) { e.preventDefault(); f(); ask(); } };
    const view = { box, bar, state: s, ask, stop() { sizes.disconnect(); views.delete(view); }, turnTo(u) { url = u; note.hidden = false; note.textContent = "Loading the 3D model…"; ask(); } }; views.add(view); return view;
  }
  async function sheet(url) {  // four sides in one picture, for a model that looks at its own work
    const o = await load(url), n = 512, c = el("canvas"); c.width = c.height = n * 2; const g = c.getContext("2d"); g.fillStyle = "#c9ced6"; g.fillRect(0, 0, n * 2, n * 2); g.fillStyle = "#222"; g.font = "20px sans-serif";
    ["front", "its left side", "back", "from above, front right"].forEach((name, i) => { const x = i % 2 * n, y = (i >> 1) * n; render(o, n, n, { turn: [0, Math.PI / 2, Math.PI, -0.7][i], tilt: i === 3 ? 0.6 : 0.05, zoom: 1.12, x: 0, y: 0, mode: 0, bumps: true }); g.drawImage(page, 0, page.height - n, n, n, x, y, n, n); g.fillText(name, x + 12, y + 26); });
    return new Promise(ok => c.toBlob(ok, "image/jpeg", 0.92));
  }
  return { show, sheet };
})();
