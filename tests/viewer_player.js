// Runs the browser player of ambr.view in Node.js, without a browser:
//
//   node viewer_player.js < job.json
//
// The job is {player, document, webgl, actions}: the path of player.js, a
// recording's document, whether the page has WebGL, and a list of
// ["show", frame] and ["hover", x, y] actions, with x and y in the model's
// coordinates (2D views). Prints what the player holds after each action as
// JSON. The page and WebGL are stand-ins that answer calls and draw nothing.

'use strict';

const fs = require('fs');
const vm = require('vm');

const job = JSON.parse(fs.readFileSync(0, 'utf8'));
const errors = [];
for (const level of ['error', 'warn']) console[level] = (...args) => errors.push(args.join(' '));

// Any function may be called; a constant is its own name.
const anything = (known) => new Proxy(known, {
  get: (target, key) => {
    if (key in target) return target[key];
    return /^[A-Z0-9_]+$/.test(String(key)) ? key : () => ({});
  },
});

const webgl = () => anything({
  getContextAttributes: () => ({}),
  getError: () => 0,
  getExtension: () => null,
  getParameter: (name) => ({ VERSION: 'WebGL 2.0', SCISSOR_BOX: [0, 0, 1, 1], VIEWPORT: [0, 0, 1, 1] }[name] ?? 16),
  getProgramInfoLog: () => '',
  getProgramParameter: (program, name) => (name === 'LINK_STATUS' ? true : 0),
  getShaderInfoLog: () => '',
  getShaderPrecisionFormat: () => ({ precision: 23, rangeMin: 127, rangeMax: 127 }),
  isContextLost: () => false,
});

class Element {
  constructor(tag) {
    Object.assign(this, { tagName: tag.toUpperCase(), children: [], style: {}, text: '' });
    Object.assign(this, { width: 800, height: 600, clientWidth: 800, clientHeight: 600 });
    this.classList = { add() {} };
    this.ownerDocument = document;
  }

  get textContent() { return this.text + this.children.map((c) => c.textContent).join(' '); }

  set textContent(value) { this.text = String(value); this.children = []; }

  append(...items) {
    for (const item of items) {
      if (item instanceof Element) this.appendChild(item);
      else this.text += item;
    }
  }

  appendChild(child) { child.parent = this; this.children.push(child); return child; }

  prepend(child) { child.parent = this; this.children.unshift(child); }

  remove() { this.parent.children = this.parent.children.filter((c) => c !== this); }

  replaceChildren(...items) { this.children = []; this.append(...items); }

  getContext(kind) {
    if (kind === '2d') return anything({});
    return job.webgl === false ? null : webgl();
  }

  getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; }

  getRootNode() { return document; }

  contains() { return false; }
}
for (const name of ['addEventListener', 'removeEventListener', 'setAttribute', 'focus']) Element.prototype[name] = () => {};

const callbacks = [];
Object.assign(globalThis, {
  window: globalThis,
  self: globalThis,
  devicePixelRatio: 1,
  addEventListener() {},
  removeEventListener() {},
  requestAnimationFrame: (callback) => callbacks.push(callback),
  getComputedStyle: () => ({ getPropertyValue: () => '#ffffff' }),
  ResizeObserver: class { observe() {} },
  document: {
    activeElement: null,
    addEventListener() {},
    createElement: (tag) => new Element(tag),
    createElementNS: (space, tag) => new Element(tag),
    getElementById: () => null,
    querySelectorAll: () => [],
    removeEventListener() {},
  },
});
document.head = new Element('head');
document.body = new Element('body');

function state(player) {
  const array = (values) => Array.from(values);
  const plane = player.scene.children.find((c) => c.isMesh);
  const drawn = ({ attributes, drawRange }, name) => {
    const { array: values, itemSize } = attributes[name];
    return array(values.slice(0, drawRange.count * itemSize));
  };
  return {
    positions: array(player.positions.slice(0, player.n * 3)),
    colors: array(player.colors.slice(0, player.n * 3)),
    edges: player.edgeGeometry ? array(player.edgeGeometry.getAttribute('position').array) : null,
    cells: plane ? {
      center: plane.position.toArray(),
      size: [plane.geometry.parameters.width, plane.geometry.parameters.height],
    } : null,
    trails: player.trailGeometry ? {
      positions: drawn(player.trailGeometry, 'position'),
      colors: drawn(player.trailGeometry, 'acolor'),
    } : null,
    cues: player.cues ? {
      entered: drawn(player.cues.entered.geometry, 'position'),
      left: drawn(player.cues.left.geometry, 'position'),
    } : null,
    cueMinPx: player.cues ? player.cues.entered.material.uniforms.uMinPx.value : null,
    cueOpacity: player.cues ? player.cues.entered.material.opacity : null,
    status: player.status.textContent,
    tip: player.tip.style.display === 'block' ? player.tip.textContent : null,
  };
}

async function main() {
  vm.runInThisContext(fs.readFileSync(job.player, 'utf8'), { filename: 'player.js' });
  const root = new Element('div');
  const player = globalThis.AmberViewer.mount(root, job.document);
  // The first animation frame means that the scene stands; without one, drawing failed.
  for (let wait = 0; wait < 500 && !callbacks.length && !errors.length; wait++) {
    await new Promise((resolve) => { setTimeout(resolve, 10); });
  }
  const out = { text: root.textContent, errors, states: [] };
  if (callbacks.length) {
    callbacks.pop()(0);
    out.states.push(state(player));
    for (const [action, ...args] of job.actions || []) {
      if (action === 'show') player.show(args[0]);
      else {
        const { camera } = player;
        const [x, y] = args;
        const w = 800;
        const h = 600;
        player.pointer = {
          x: ((x - camera.position.x - camera.left) / (camera.right - camera.left)) * w,
          y: ((camera.top - y + camera.position.y) / (camera.top - camera.bottom)) * h,
          w, h,
        };
        player.updateTip();
      }
      if (callbacks.length) callbacks.pop()(0);
      out.states.push(state(player));
    }
  }
  process.stdout.write(JSON.stringify(out), () => process.exit());
}

main().catch((err) => { process.stderr.write(`${err.stack}\n`); process.exit(1); });
