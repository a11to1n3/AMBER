// Browser player for recordings made by ``ambr.animate``.
//
// ``mount(element, data)`` renders one recording: agents as points (circles,
// squares or shaded spheres), an optional cell layer, optional network edges,
// playback controls, a legend and a chart of model reporters. ``data`` is the
// JSON document written by ``ambr/viewer.py``; see that module for the format.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const SHAPES = { circle: 0, square: 1, sphere: 2, ring: 3, cross: 4 };
const CUES = { entered: ['ring', '#009E73'], left: ['cross', '#D55E00'] };
const SERIES_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9'];
const FPS_CHOICES = [2, 5, 10, 20, 30, 60];

const CSS = `
.amb-root{--amb-fg:#1d1d1f;--amb-muted:#6e6e73;--amb-bg:#ffffff;--amb-panel:#f5f5f7;--amb-line:#d2d2d7;--amb-accent:#0072B2;
  font:13px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--amb-fg);background:var(--amb-bg);
  border:1px solid var(--amb-line);border-radius:8px;overflow:hidden;display:flex;flex-direction:column;outline:none}
@media (prefers-color-scheme:dark){.amb-root.amb-auto{--amb-fg:#f5f5f7;--amb-muted:#a1a1a6;--amb-bg:#1c1c1e;--amb-panel:#2c2c2e;--amb-line:#3a3a3c;--amb-accent:#56B4E9}}
.amb-root.amb-dark{--amb-fg:#f5f5f7;--amb-muted:#a1a1a6;--amb-bg:#1c1c1e;--amb-panel:#2c2c2e;--amb-line:#3a3a3c;--amb-accent:#56B4E9}
.amb-root:focus-visible{box-shadow:0 0 0 2px var(--amb-accent)}
.amb-stage{position:relative;flex:1 1 auto;min-height:200px}
.amb-stage canvas{display:block;width:100%;height:100%}
.amb-title{position:absolute;left:10px;top:8px;font-weight:600;pointer-events:none;text-shadow:0 0 3px var(--amb-bg)}
.amb-status{position:absolute;right:10px;top:8px;color:var(--amb-muted);font-variant-numeric:tabular-nums;pointer-events:none;text-shadow:0 0 3px var(--amb-bg)}
.amb-tip{position:absolute;pointer-events:none;background:var(--amb-panel);border:1px solid var(--amb-line);border-radius:4px;padding:2px 6px;
  font-variant-numeric:tabular-nums;white-space:nowrap;display:none;transform:translate(12px,-50%)}
.amb-msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--amb-muted)}
.amb-bar{display:flex;align-items:center;gap:6px;padding:6px 8px;background:var(--amb-panel);border-top:1px solid var(--amb-line)}
.amb-bar button,.amb-bar select{font:inherit;color:var(--amb-fg);background:var(--amb-bg);border:1px solid var(--amb-line);border-radius:5px;
  height:26px;min-width:28px;padding:0 6px;cursor:pointer}
.amb-bar button:hover{border-color:var(--amb-accent)}
.amb-bar input[type=range]{flex:1 1 auto;accent-color:var(--amb-accent);min-width:60px}
.amb-t{min-width:92px;text-align:right;font-variant-numeric:tabular-nums;color:var(--amb-muted)}
.amb-foot{display:flex;flex-wrap:wrap;gap:4px 18px;padding:6px 10px;border-top:1px solid var(--amb-line);align-items:center}
.amb-foot:empty{display:none}
.amb-legend{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:center}
.amb-legend .amb-key{display:inline-flex;align-items:center;gap:5px}
.amb-legend .amb-sw{width:11px;height:11px;border-radius:50%;border:1px solid rgba(0,0,0,.15)}
.amb-legend .amb-grad{width:120px;height:10px;border-radius:2px;border:1px solid rgba(0,0,0,.15)}
.amb-legend .amb-name{color:var(--amb-muted)}
.amb-chart{width:100%;height:120px;display:block;border-top:1px solid var(--amb-line)}
.amb-series{display:flex;flex-wrap:wrap;gap:2px 14px;padding:4px 10px 6px;font-variant-numeric:tabular-nums}
.amb-series span i{display:inline-block;width:10px;height:3px;vertical-align:middle;margin-right:5px;border-radius:1px}
`;

const VERTEX = `
attribute float asize;
attribute vec3 acolor;
uniform float uScale;
uniform float uPerspective;
uniform float uMinPx;
varying vec3 vColor;
varying float vPointSize;
void main() {
  vColor = acolor;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float px = uPerspective > 0.5 ? asize * uScale / max(-mv.z, 1e-6) : asize * uScale;
  gl_PointSize = max(px, uMinPx);
  vPointSize = gl_PointSize;
}`;

const FRAGMENT = `
uniform int uShape;
varying vec3 vColor;
varying float vPointSize;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (uShape != 1 && r2 > 1.0) discard;
  // Keep at least 1.6 px of stroke, even when the ring is only a few pixels across.
  float stroke = max(0.28, 3.2 / max(vPointSize, 1.0));
  float inner = 1.0 - stroke;
  if (uShape == 3 && r2 < inner * inner) discard;
  float arm = max(0.22, 2.4 / max(vPointSize, 1.0));
  if (uShape == 4 && abs(abs(p.x) - abs(p.y)) > arm) discard;
  vec3 c = vColor;
  if (uShape == 2) {
    vec3 n = vec3(p.x, -p.y, sqrt(max(1.0 - r2, 0.0)));
    float lambert = max(dot(n, normalize(vec3(0.35, 0.55, 0.75))), 0.0);
    c = vColor * (0.38 + 0.72 * lambert);
  } else if (uShape == 1) {
    float edge = max(abs(p.x), abs(p.y));
    if (edge > 0.9) c = vColor * 0.82;
  } else if (uShape == 0 && r2 > 0.78) {
    c = vColor * 0.72;
  }
  gl_FragColor = vec4(c, 1.0);
}`;

const TRAIL_VERTEX = `
attribute vec4 acolor;
varying vec4 vColor;
void main() {
  vColor = acolor;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const TRAIL_FRAGMENT = `
varying vec4 vColor;
void main() { gl_FragColor = vColor; }`;

// Split a trail at each periodic seam, in the order the move crosses them.
// Seams crossed together, as at a corner, wrap together. A long move on an
// axis that does not wrap stays one piece, even when it crosses half the view.
function trailPieces(start, end, bounds, periodic) {
  const dims = bounds.length;
  const wrapped = [];
  const crossed = [];
  let any = false;
  for (let d = 0; d < dims; d++) {
    let delta = end[d] - start[d];
    crossed[d] = false;
    const span = bounds[d][1] - bounds[d][0];
    if (periodic[d] && span > 0 && delta > span / 2) {
      delta -= span;
      crossed[d] = true;
      any = true;
    } else if (periodic[d] && span > 0 && delta < -span / 2) {
      delta += span;
      crossed[d] = true;
      any = true;
    }
    wrapped[d] = delta;
  }
  if (!any) return [[start, end]];
  const spanOf = (d) => bounds[d][1] - bounds[d][0];
  const pointAt = (t) => start.map((value, d) => (
    d < dims ? value + t * wrapped[d] : value + t * (end[d] - start[d])));
  const fold = (point, axes) => {
    const next = point.slice();
    for (const d of axes) next[d] += wrapped[d] > 0 ? -spanOf(d) : spanOf(d);
    return next;
  };
  const same = (a, b) => a.every((value, d) => Math.abs(value - b[d]) <= 1e-9);
  const hits = [];
  const drawn = start.slice();
  const done = [];
  for (let d = 0; d < dims; d++) {
    if (!crossed[d] || wrapped[d] === 0) continue;
    const edge = wrapped[d] > 0 ? bounds[d][1] : bounds[d][0];
    const t = (edge - start[d]) / wrapped[d];
    if (t <= 1e-12) {
      drawn[d] = wrapped[d] > 0 ? bounds[d][0] : bounds[d][1];
      done.push(d);
    } else if (t <= 1 + 1e-12) {
      hits.push([Math.min(t, 1), d]);
    }
  }
  hits.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const pieces = [];
  let index = 0;
  while (index < hits.length) {
    const t = hits[index][0];
    const group = [];
    while (index < hits.length && Math.abs(hits[index][0] - t) <= 1e-9) group.push(hits[index++][1]);
    const exitAt = fold(pointAt(t), done);
    if (!same(drawn, exitAt)) pieces.push([drawn.slice(), exitAt]);
    const entry = exitAt.slice();
    for (const d of group) {
      entry[d] = wrapped[d] > 0 ? bounds[d][0] : bounds[d][1];
      done.push(d);
    }
    drawn.splice(0, drawn.length, ...entry);
  }
  if (!pieces.length || !same(drawn, end)) pieces.push([drawn.slice(), end.slice()]);
  return pieces;
}

function el(tag, cls, parent, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

async function decodeBlob(blob) {
  const raw = atob(blob.b64);
  let bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  if (blob.z) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  switch (blob.dtype) {
    case 'u8': return new Uint8Array(buffer);
    case 'u16': return new Uint16Array(buffer);
    case 'u32': return new Uint32Array(buffer);
    case 'i32': return new Int32Array(buffer);
    case 'f32': return new Float32Array(buffer);
    default: throw new Error(`unknown blob dtype ${blob.dtype}`);
  }
}

// Palette entries are CSS colors; THREE.Color parses names, hex and rgb().
function paletteBytes(colors) {
  const out = new Uint8Array(colors.length * 3);
  colors.forEach((css, i) => {
    const hex = new THREE.Color(css).getHex();
    out[i * 3] = (hex >> 16) & 255;
    out[i * 3 + 1] = (hex >> 8) & 255;
    out[i * 3 + 2] = hex & 255;
  });
  return out;
}

function cssOf(bytes, i) {
  return `rgb(${bytes[i * 3]},${bytes[i * 3 + 1]},${bytes[i * 3 + 2]})`;
}

function formatValue(v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return String(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}

class Player {
  constructor(root, data) {
    this.data = data;
    this.root = root;
    this.dims = data.dims;
    this.frame = 0;
    this.playing = false;
    this.fps = data.fps || 10;
    this.lastAdvance = 0;
    this.blobs = null;
    this.buildDom();
  }

  buildDom() {
    const { root, data } = this;
    root.classList.add('amb-root');
    const theme = data.theme || 'auto';
    if (theme === 'auto') root.classList.add('amb-auto');
    else if (theme === 'dark') root.classList.add('amb-dark');
    root.tabIndex = 0;
    if (!document.getElementById('amb-style')) {
      const style = el('style', null, document.head);
      style.id = 'amb-style';
      style.textContent = CSS;
    }
    root.style.height = `${data.height}px`;
    this.stage = el('div', 'amb-stage', root);
    this.msg = el('div', 'amb-msg', this.stage, 'Loading…');
    if (data.title) el('div', 'amb-title', this.stage, data.title);
    this.status = el('div', 'amb-status', this.stage);
    this.tip = el('div', 'amb-tip', this.stage);

    const bar = el('div', 'amb-bar', root);
    const button = (label, title, fn) => {
      const b = el('button', null, bar, label);
      b.title = title;
      b.type = 'button';
      b.addEventListener('click', () => { fn(); root.focus(); });
      return b;
    };
    button('⏮', 'First frame (Home)', () => this.show(0));
    button('◀', 'Previous frame (←)', () => this.step(-1));
    this.playButton = button('▶', 'Play / pause (Space)', () => this.toggle());
    button('▶|', 'Next frame (→)', () => this.step(1));
    this.slider = el('input', null, bar);
    this.slider.type = 'range';
    this.slider.min = 0;
    this.slider.max = Math.max(data.frames.length - 1, 0);
    this.slider.value = 0;
    this.slider.setAttribute('aria-label', 'Frame');
    this.slider.addEventListener('input', () => { this.pause(); this.show(+this.slider.value); });
    this.tLabel = el('span', 'amb-t', bar);
    this.fpsSelect = el('select', null, bar);
    this.fpsSelect.title = 'Frames per second';
    for (const f of FPS_CHOICES) {
      const o = el('option', null, this.fpsSelect, `${f} fps`);
      o.value = f;
      if (f === this.fps) o.selected = true;
    }
    if (!FPS_CHOICES.includes(this.fps)) {
      const o = el('option', null, this.fpsSelect, `${this.fps} fps`);
      o.value = this.fps;
      o.selected = true;
    }
    this.fpsSelect.addEventListener('change', () => { this.fps = +this.fpsSelect.value; });
    button('⤢', 'Fit view (F)', () => this.fit());

    this.foot = el('div', 'amb-foot', root);
    this.buildLegend();
    if (data.chart && data.chart.names.length) {
      this.chartCanvas = el('canvas', 'amb-chart', root);
      this.seriesRow = el('div', 'amb-series', root);
    }

    // Keys work while the player has focus, or anywhere on a page that holds only this player
    // (a saved HTML file, or the iframe a notebook shows).
    window.addEventListener('keydown', (e) => {
      if (!this.blobs || e.altKey || e.ctrlKey || e.metaKey) return;
      const active = document.activeElement;
      const pageFocus = (!active || active === document.body) && document.querySelectorAll('.amb-root').length === 1;
      if (!pageFocus && !root.contains(active)) return;
      if (active && (active.tagName === 'SELECT' || active.tagName === 'INPUT')) return;
      const keys = { ' ': () => this.toggle(), ArrowLeft: () => this.step(-1), ArrowRight: () => this.step(1),
        Home: () => this.show(0), End: () => this.show(this.data.frames.length - 1), f: () => this.fit() };
      if (keys[e.key]) { e.preventDefault(); keys[e.key](); }
    });
  }

  buildLegend() {
    const { data } = this;
    const add = (spec) => {
      if (!spec || spec.kind === 'constant') return;
      const box = el('div', 'amb-legend', this.foot);
      if (spec.name) el('span', 'amb-name', box, spec.name);
      if (spec.kind === 'categorical') {
        const bytes = paletteBytes(spec.colors);
        spec.labels.forEach((label, i) => {
          const key = el('span', 'amb-key', box);
          const sw = el('span', 'amb-sw', key);
          sw.style.background = cssOf(bytes, i);
          el('span', null, key, label);
        });
      } else {
        el('span', null, box, formatValue(spec.vmin));
        const grad = el('span', 'amb-grad', box);
        const stops = [];
        for (let i = 0; i <= 8; i++) stops.push(spec.lut[Math.round((i / 8) * (spec.lut.length - 1))]);
        grad.style.background = `linear-gradient(to right, ${stops.join(',')})`;
        el('span', null, box, formatValue(spec.vmax));
        if (spec.missing) {
          const key = el('span', 'amb-key', box);
          el('span', 'amb-sw', key).style.background = cssOf(paletteBytes([spec.missing]), 0);
          el('span', null, key, 'missing');
        }
      }
    };
    add(data.color);
    if (data.cells) add(data.cells.color);
  }

  async start() {
    const { data } = this;
    try {
      this.blobs = await Promise.all(data.blobs.map(decodeBlob));
    } catch (err) {
      this.msg.textContent = `Could not decode the recording: ${err.message}`;
      throw err;
    }
    this.colorBytes = this.colorTable(data.color);
    this.cellBytes = data.cells ? this.colorTable(data.cells.color) : null;
    try {
      this.buildScene();
    } catch (err) {
      this.msg.textContent = `The player needs a browser with WebGL 2 and could not start. (${err.message})`;
      throw err;
    }
    this.msg.remove();
    this.show(0);
    new ResizeObserver(() => this.resize()).observe(this.stage);
    this.resize();
    this.fit();
    const loop = (now) => {
      if (this.playing && now - this.lastAdvance >= 1000 / this.fps) {
        this.lastAdvance = now;
        if (this.frame >= this.data.frames.length - 1) this.pause();
        else this.show(this.frame + 1);
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    if (data.autoplay) this.play();
  }

  colorTable(spec) {
    if (!spec) return null;
    if (spec.kind === 'continuous') return paletteBytes(spec.missing ? [...spec.lut, spec.missing] : spec.lut);
    return paletteBytes(spec.colors);
  }

  buildScene() {
    const { data } = this;
    const bounds = data.bounds;
    this.center = bounds.map(([a, b]) => (a + b) / 2);
    this.extent = bounds.map(([a, b]) => Math.max(b - a, 1e-9));
    if (this.dims === 2) {
      this.center.push(0);
      this.extent.push(0);
    }

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.stage.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    const bg = data.background || getComputedStyle(this.root).getPropertyValue('--amb-bg').trim() || '#ffffff';
    this.scene.background = new THREE.Color(bg);
    const bgLum = this.scene.background.getHSL({}).l;
    const lineColor = bgLum > 0.5 ? 0xa1a1a8 : 0x636366;

    if (this.dims === 3) {
      this.camera = new THREE.PerspectiveCamera(40, 1, 1e-3, 1e7);
      this.camera.up.set(0, 0, 1);
    } else {
      this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1e6, 1e6);
      this.camera.position.set(this.center[0], this.center[1], 10);
    }
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.15;
    if (this.dims === 2) {
      this.controls.enableRotate = false;
      this.controls.screenSpacePanning = true;
      this.controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
      this.controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
    }
    this.controls.addEventListener('change', () => this.updatePointScale());

    // Outline of the world bounds.
    const [x0, x1] = bounds[0];
    const [y0, y1] = bounds[1];
    let outline;
    if (this.dims === 3) {
      const [z0, z1] = bounds[2];
      const box = new THREE.Box3(new THREE.Vector3(x0, y0, z0), new THREE.Vector3(x1, y1, z1));
      outline = new THREE.Box3Helper(box, lineColor);
    } else {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x0, y0, -0.02), new THREE.Vector3(x1, y0, -0.02),
        new THREE.Vector3(x1, y1, -0.02), new THREE.Vector3(x0, y1, -0.02)]);
      outline = new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: lineColor }));
    }
    this.scene.add(outline);

    // Cell layer: a texture over its own bounds, indexed [x, y].
    if (data.cells) {
      const { width, height } = data.cells;
      const [[left, right], [bottom, top]] = data.cells.bounds;
      this.cellData = new Uint8Array(width * height * 4);
      this.cellTexture = new THREE.DataTexture(this.cellData, width, height, THREE.RGBAFormat);
      this.cellTexture.magFilter = THREE.NearestFilter;
      this.cellTexture.minFilter = THREE.NearestFilter;
      this.cellTexture.colorSpace = THREE.SRGBColorSpace;
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(right - left, top - bottom),
        new THREE.MeshBasicMaterial({ map: this.cellTexture }));
      plane.position.set((left + right) / 2, (bottom + top) / 2, -0.05);
      this.scene.add(plane);
    }

    // Network edges, between agents or between nodes with positions of their own.
    if (data.edges) {
      if (data.nodes) {
        this.nodePositions = new Float32Array(data.nodes.n * 3);
        this.unpack(this.blob(data.nodes.pos), data.nodes.n, this.nodePositions);
      }
      this.edgeGeometry = new THREE.BufferGeometry();
      this.edgeLines = new THREE.LineSegments(this.edgeGeometry, new THREE.LineBasicMaterial({
        color: lineColor, transparent: true, opacity: 0.45 }));
      this.edgeLines.frustumCulled = false;
      this.scene.add(this.edgeLines);
    }

    // Agents.
    const capacity = Math.max(1, ...data.frames.map((f) => f.n));
    this.positions = new Float32Array(capacity * 3);
    this.colors = new Uint8Array(capacity * 3);
    this.sizes = new Float32Array(capacity).fill(data.size.base);
    this.geometry = new THREE.BufferGeometry();
    this.positionAttr = new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage);
    this.colorAttr = new THREE.BufferAttribute(this.colors, 3, true).setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute('position', this.positionAttr);
    this.geometry.setAttribute('acolor', this.colorAttr);
    this.geometry.setAttribute('asize', this.sizeAttr);
    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: {
        uScale: { value: 1 },
        uPerspective: { value: this.dims === 3 ? 1 : 0 },
        uMinPx: { value: 1.5 },
        uShape: { value: SHAPES[data.shape] ?? 0 },
      },
    });
    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    // Hovering looks for agents inside this sphere, which three.js would otherwise fit to the
    // agents of the first frame it draws. Every frame's agents are inside the bounds.
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(...this.center),
      Math.hypot(...this.extent) / 2 + data.offset * 2);

    // Trails and cues follow agents from frame to frame by id, so they need recorded ids.
    const named = data.frames.every((f) => f.ids !== undefined);
    this.trailLength = named ? Math.min(data.trails || 0, data.frames.length - 1) : 0;
    if (this.trailLength > 0) this.buildTrails(capacity);
    if (named && data.cues) this.buildCues(capacity);

    this.raycaster = new THREE.Raycaster();
    this.pointer = null;
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      this.pointer = { x: e.clientX - r.left, y: e.clientY - r.top, w: r.width, h: r.height };
      this.updateTip();
    });
    canvas.addEventListener('pointerleave', () => { this.pointer = null; this.tip.style.display = 'none'; });
  }

  buildTrails(capacity) {
    // Each seam adds a piece: 3 in 2D, and 4 when all three axes wrap apart.
    const ends = capacity * this.trailLength * 8;
    const attribute = (array, size, normalized) => new THREE.BufferAttribute(array, size, normalized)
      .setUsage(THREE.DynamicDrawUsage);
    this.trailGeometry = new THREE.BufferGeometry();
    this.trailGeometry.setAttribute('position', attribute(new Float32Array(ends * 3), 3));
    this.trailGeometry.setAttribute('acolor', attribute(new Uint8Array(ends * 4), 4, true));
    const lines = new THREE.LineSegments(this.trailGeometry, new THREE.ShaderMaterial({
      vertexShader: TRAIL_VERTEX, fragmentShader: TRAIL_FRAGMENT, transparent: true, depthWrite: false }));
    lines.frustumCulled = false;
    this.scene.add(lines);
    if (this.dims === 2) {
      // All of a 2D scene is at one depth, so agents cover trails only if they are drawn later.
      this.material.transparent = true;
      this.points.renderOrder = 1;
    }
  }

  buildCues(capacity) {
    this.cues = {};
    for (const [change, [shape, css]] of Object.entries(CUES)) {
      const color = paletteBytes([css]);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(capacity * 3), 3)
        .setUsage(THREE.DynamicDrawUsage));
      geometry.setAttribute('acolor', new THREE.BufferAttribute(
        new Uint8Array(capacity * 3).map((_, i) => color[i % 3]), 3, true));
      geometry.setAttribute('asize', new THREE.BufferAttribute(new Float32Array(capacity), 1)
        .setUsage(THREE.DynamicDrawUsage));
      const marks = new THREE.Points(geometry, new THREE.ShaderMaterial({
        vertexShader: VERTEX,
        fragmentShader: FRAGMENT,
        // The scale is the agents' own uniform, which follows the zoom.
        uniforms: { ...this.material.uniforms,
          uMinPx: { value: 9 * this.renderer.getPixelRatio() },
          uShape: { value: SHAPES[shape] } },
        transparent: true,
        opacity: 0.95,
      }));
      marks.frustumCulled = false;
      marks.renderOrder = 2;
      this.scene.add(marks);
      this.cues[change] = marks;
    }
  }

  resize() {
    if (!this.renderer) return;
    const w = Math.max(this.stage.clientWidth, 1);
    const h = Math.max(this.stage.clientHeight, 1);
    this.renderer.setSize(w, h, false);
    if (this.dims === 3) {
      this.camera.aspect = w / h;
    } else {
      const half = (this.camera.top - this.camera.bottom) / 2;
      this.camera.left = -half * (w / h);
      this.camera.right = half * (w / h);
    }
    this.camera.updateProjectionMatrix();
    this.updatePointScale();
    this.drawChart();
  }

  fit() {
    if (!this.camera) return;
    const w = Math.max(this.stage.clientWidth, 1);
    const h = Math.max(this.stage.clientHeight, 1);
    const [cx, cy, cz] = this.center;
    const [ex, ey, ez] = this.extent;
    if (this.dims === 3) {
      const radius = 0.5 * Math.sqrt(ex * ex + ey * ey + ez * ez);
      const dist = radius / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * (this.cues ? 1.12 : 1.05);
      const dir = new THREE.Vector3(1.0, -1.4, 0.9).normalize();
      this.camera.position.set(cx + dir.x * dist, cy + dir.y * dist, cz + dir.z * dist);
      this.camera.near = dist / 1000;
      this.camera.far = dist * 100;
    } else {
      const margin = this.cues ? 1.14 : 1.06;
      const half = Math.max(ey / 2, (ex / 2) * (h / w)) * margin;
      this.camera.top = half;
      this.camera.bottom = -half;
      this.camera.left = -half * (w / h);
      this.camera.right = half * (w / h);
      this.camera.zoom = 1;
      this.camera.position.set(cx, cy, 10);
    }
    this.controls.target.set(cx, cy, cz);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.updatePointScale();
  }

  updatePointScale() {
    if (!this.material) return;
    const hPx = this.renderer.domElement.height; // framebuffer pixels
    if (this.dims === 3) {
      this.material.uniforms.uScale.value = hPx / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)));
    } else {
      this.material.uniforms.uScale.value = (hPx * this.camera.zoom) / (this.camera.top - this.camera.bottom);
    }
    this.material.uniforms.uMinPx.value = 1.5 * this.renderer.getPixelRatio();
    if (this.cues) {
      for (const marks of Object.values(this.cues)) {
        marks.material.uniforms.uMinPx.value = 9 * this.renderer.getPixelRatio();
      }
    }
  }

  blob(ref) {
    return ref === null || ref === undefined ? null : this.blobs[ref];
  }

  // Positions: uint16 quantised over the bounds, interleaved by dimension.
  unpack(q, n, out) {
    const { data, dims } = this;
    for (let d = 0; d < 3; d++) {
      const [lo, hi] = d < dims ? data.bounds[d] : [0, 0];
      const scale = (hi - lo) / 65535;
      const offset = d < dims ? data.offset : 0;
      for (let i = 0; i < n; i++) out[i * 3 + d] = d < dims ? lo + q[i * dims + d] * scale + offset : 0;
    }
  }

  framePositions(f) {
    const out = new Float32Array(f.n * 3);
    this.unpack(this.blob(f.pos), f.n, out);
    return out;
  }

  // One byte per agent, linear between size.min and size.max.
  sizeOf(f, i) {
    const s = this.blob(f.size);
    const { base, min, max } = this.data.size;
    return s ? min + (s[i] / 255) * (max - min) : base;
  }

  // Join each agent's position to its positions in the frames before, fading with age. A trail
  // stops at a frame that lacks the agent. On a periodic axis it splits at the edge.
  showTrails() {
    const { frames, bounds } = this.data;
    const periodic = this.data.periodic || [];
    const { position, acolor } = this.trailGeometry.attributes;
    const row = new Map();
    this.blob(frames[this.frame].ids).forEach((id, i) => row.set(id, i));
    let count = 0;
    let newer = this.positions;
    const write = (from, to, color, near, far) => {
      for (let d = 0; d < 3; d++) {
        position.array[count * 3 + d] = from[d];
        position.array[count * 3 + 3 + d] = to[d];
        acolor.array[count * 4 + d] = color[d];
        acolor.array[count * 4 + 4 + d] = color[d];
      }
      acolor.array[count * 4 + 3] = near;
      acolor.array[count * 4 + 7] = far;
      count += 2;
    };
    for (let age = 0; age < this.trailLength && age < this.frame; age++) {
      const f = frames[this.frame - 1 - age];
      const ids = this.blob(f.ids);
      const at = this.framePositions(f);
      const older = new Float32Array(this.n * 3).fill(NaN);
      const near = Math.round(190 * (1 - age / this.trailLength) ** 1.4);
      const far = Math.round(190 * (1 - (age + 1) / this.trailLength) ** 1.4);
      for (let k = 0; k < f.n; k++) {
        const i = row.get(ids[k]);
        if (i === undefined || Number.isNaN(newer[i * 3])) continue;
        const start = [newer[i * 3], newer[i * 3 + 1], newer[i * 3 + 2]];
        const end = [at[k * 3], at[k * 3 + 1], at[k * 3 + 2]];
        for (let d = 0; d < 3; d++) older[i * 3 + d] = end[d];
        const color = [this.colors[i * 3], this.colors[i * 3 + 1], this.colors[i * 3 + 2]];
        for (const [from, to] of trailPieces(start, end, bounds, periodic)) {
          write(from, to, color, near, far);
        }
      }
      newer = older;
    }
    position.needsUpdate = true;
    acolor.needsUpdate = true;
    this.trailGeometry.setDrawRange(0, count);
  }

  // Mark the agents that entered or left since the previous frame, the latter where they were.
  showCues() {
    const now = this.data.frames[this.frame];
    const before = this.data.frames[this.frame - 1] || now;
    const mark = ({ geometry }, f, other) => {
      const known = new Set(this.blob(other.ids));
      const at = this.framePositions(f);
      const { position, asize } = geometry.attributes;
      let count = 0;
      this.blob(f.ids).forEach((id, i) => {
        if (known.has(id)) return;
        position.array.set(at.subarray(i * 3, i * 3 + 3), count * 3);
        asize.array[count] = 1.15 * this.sizeOf(f, i);
        count += 1;
      });
      position.needsUpdate = true;
      asize.needsUpdate = true;
      geometry.setDrawRange(0, count);
      return count;
    };
    const entered = mark(this.cues.entered, now, before);
    const left = mark(this.cues.left, before, now);
    return ` · ${entered.toLocaleString()} new · ${left.toLocaleString()} gone`;
  }

  show(index) {
    const { data } = this;
    const count = data.frames.length;
    if (!count || !this.points) return;
    this.frame = Math.min(Math.max(index, 0), count - 1);
    const f = data.frames[this.frame];
    const n = f.n;
    this.n = n;

    this.unpack(this.blob(f.pos), n, this.positions);
    this.positionAttr.needsUpdate = true;

    // Colors: one byte per agent, an index into the palette or the color map. The index
    // after the color map's last color is a missing value.
    const spec = data.color;
    if (spec.kind === 'constant') {
      for (let i = 0; i < n; i++) {
        this.colors[i * 3] = this.colorBytes[0];
        this.colors[i * 3 + 1] = this.colorBytes[1];
        this.colors[i * 3 + 2] = this.colorBytes[2];
      }
    } else {
      const c = this.blob(f.col);
      for (let i = 0; i < n; i++) {
        const k = c[i] * 3;
        this.colors[i * 3] = this.colorBytes[k];
        this.colors[i * 3 + 1] = this.colorBytes[k + 1];
        this.colors[i * 3 + 2] = this.colorBytes[k + 2];
      }
    }
    this.colorAttr.needsUpdate = true;

    for (let i = 0; i < n; i++) this.sizes[i] = this.sizeOf(f, i);
    this.sizeAttr.needsUpdate = true;
    this.geometry.setDrawRange(0, n);
    if (this.trailGeometry) this.showTrails();

    if (data.edges) {
      const e = this.blob(f.edges);
      const m = e ? e.length / 2 : 0;
      const arr = new Float32Array(m * 6);
      const ends = this.nodePositions || this.positions;
      const below = this.dims === 2 ? 0.01 : 0;
      for (let k = 0; k < m; k++) {
        const a = e[2 * k] * 3;
        const b = e[2 * k + 1] * 3;
        arr[k * 6] = ends[a];
        arr[k * 6 + 1] = ends[a + 1];
        arr[k * 6 + 2] = ends[a + 2] - below;
        arr[k * 6 + 3] = ends[b];
        arr[k * 6 + 4] = ends[b + 1];
        arr[k * 6 + 5] = ends[b + 2] - below;
      }
      this.edgeGeometry.setAttribute('position', new THREE.BufferAttribute(arr, 3));
      this.edgeGeometry.computeBoundingSphere();
      this.edgeCount = m;
    }

    if (data.cells) {
      const cells = this.blob(f.cells);
      const { width, height } = data.cells;
      // Recording order is [x, y] (x-major); the texture wants rows of x.
      for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++) {
          const k = cells[x * height + y] * 3;
          const o = (y * width + x) * 4;
          this.cellData[o] = this.cellBytes[k];
          this.cellData[o + 1] = this.cellBytes[k + 1];
          this.cellData[o + 2] = this.cellBytes[k + 2];
          this.cellData[o + 3] = 255;
        }
      }
      this.cellTexture.needsUpdate = true;
    }

    this.slider.value = this.frame;
    this.tLabel.textContent = `t = ${f.t} / ${data.frames[count - 1].t}`;
    let status = `${n.toLocaleString()} agents`;
    if (data.edges) status += ` · ${this.edgeCount.toLocaleString()} edges`;
    if (this.cues) status += this.showCues();
    this.status.textContent = status;
    this.drawChart();
    this.updateTip();
  }

  step(delta) {
    this.pause();
    this.show(this.frame + delta);
  }

  play() {
    if (this.frame >= this.data.frames.length - 1) this.show(0);
    this.playing = true;
    this.playButton.textContent = '⏸';
  }

  pause() {
    this.playing = false;
    this.playButton.textContent = '▶';
  }

  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }

  updateTip() {
    const p = this.pointer;
    if (!p || !this.points || !this.n || this.n > 300000) {
      this.tip.style.display = 'none';
      return;
    }
    const ndc = new THREE.Vector2((p.x / p.w) * 2 - 1, -(p.y / p.h) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    // Pick within the drawn radius: the world size of a point at this zoom.
    const pxPerWorld = this.dims === 3 ? null : (p.h * this.camera.zoom) / (this.camera.top - this.camera.bottom);
    this.raycaster.params.Points.threshold = this.dims === 3
      ? this.data.size.base * 0.6
      : Math.max(this.data.size.base / 2, 4 / pxPerWorld);
    const hits = this.raycaster.intersectObject(this.points);
    const hit = hits.find((h) => h.index < this.n);
    if (!hit) {
      this.tip.style.display = 'none';
      return;
    }
    const f = this.data.frames[this.frame];
    const ids = this.blob(f.ids);
    let text = `agent ${ids ? ids[hit.index] : hit.index}`;
    const spec = this.data.color;
    if (spec.kind === 'categorical') {
      text += ` · ${spec.name || 'color'}: ${spec.labels[this.blob(f.col)[hit.index]]}`;
    } else if (spec.kind === 'continuous') {
      const k = this.blob(f.col)[hit.index];
      const v = spec.vmin + (k / (spec.lut.length - 1)) * (spec.vmax - spec.vmin);
      text += ` · ${spec.name || 'color'}: ${k < spec.lut.length ? `≈${formatValue(v)}` : 'missing'}`;
    }
    this.tip.textContent = text;
    this.tip.style.left = `${p.x}px`;
    this.tip.style.top = `${p.y}px`;
    this.tip.style.display = 'block';
  }

  drawChart() {
    const chart = this.data.chart;
    if (!this.chartCanvas || !chart) return;
    const canvas = this.chartCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const style = getComputedStyle(this.root);
    const muted = style.getPropertyValue('--amb-muted').trim() || '#6e6e73';
    const lineColor = style.getPropertyValue('--amb-line').trim() || '#d2d2d7';
    const ts = chart.t;
    if (!ts.length) return;
    const t0 = ts[0];
    const t1 = ts[ts.length - 1] === t0 ? t0 + 1 : ts[ts.length - 1];
    const left = 8;
    const right = w - 8;
    const top = 8;
    const bottom = h - 18;
    const xOf = (t) => left + ((t - t0) / (t1 - t0)) * (right - left);
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, bottom + 0.5);
    ctx.lineTo(right, bottom + 0.5);
    ctx.stroke();
    ctx.fillStyle = muted;
    ctx.font = '11px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif';
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(`t = ${t0}`, left, bottom + 3);
    ctx.textAlign = 'right';
    ctx.fillText(`${ts[ts.length - 1]}`, right, bottom + 3);

    // Each series is scaled to its own range so differently sized reporters share the panel.
    const tNow = this.data.frames.length ? this.data.frames[this.frame].t : t0;
    const parts = [];
    chart.names.forEach((name, k) => {
      const ys = chart.values[k];
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of ys) if (v !== null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      if (!Number.isFinite(lo)) return;
      if (hi === lo) { hi += 1; lo -= 1; }
      const yOf = (v) => bottom - ((v - lo) / (hi - lo)) * (bottom - top);
      const color = SERIES_COLORS[k % SERIES_COLORS.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      ys.forEach((v, i) => {
        if (v === null || !Number.isFinite(v)) { started = false; return; }
        const x = xOf(ts[i]);
        const y = yOf(v);
        if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; }
      });
      ctx.stroke();
      // Value at the current frame's step (the last reporter row at or before it).
      let current = null;
      for (let i = 0; i < ts.length && ts[i] <= tNow; i++) if (ys[i] !== null) current = ys[i];
      parts.push({ name, color, current });
    });
    const xNow = xOf(tNow);
    ctx.strokeStyle = muted;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xNow + 0.5, top);
    ctx.lineTo(xNow + 0.5, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    this.seriesRow.replaceChildren(...parts.map(({ name, color, current }) => {
      const span = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.background = color;
      span.append(swatch, `${name} ${current === null ? '–' : formatValue(current)}`);
      return span;
    }));
  }
}

export function mount(element, data) {
  const player = new Player(element, data);
  player.start().catch((err) => console.error('ambr viewer:', err));
  return player;
}
