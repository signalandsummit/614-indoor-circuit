import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const $ = id => document.getElementById(id);
const b64 = id => Uint8Array.from(atob($(id).textContent.trim()), c => c.charCodeAt(0));
const unzip = async bytes => new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1c1e24);
const camera = new THREE.PerspectiveCamera(45, 1, 0.08, 600);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.maxPolarAngle = Math.PI * 0.49;
orbit.minDistance = 6;
orbit.maxDistance = 220;

// ---- centreline, in the same coordinates as the model
const C = JSON.parse($('line').textContent);
const n = C.length;
const xs = C.map(p => p[0]), ys = C.map(p => p[1]);
const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
const P = C.map(p => new THREE.Vector3(p[0] - cx, p[2], -(p[1] - cy)));
const s = [0];
for (let i = 0; i < n; i++) s.push(s[i] + P[i].distanceTo(P[(i + 1) % n]));
const LAP = s[n];

// ---- a simple speed profile: corner grip, then acceleration and lift-off limits
const V = P.map((p, i) => {
  const a = P[(i - 8 + n) % n], b = P[(i + 8) % n];
  const u = { x: p.x - a.x, z: p.z - a.z }, v = { x: b.x - p.x, z: b.z - p.z };
  const cross = Math.abs(u.x * v.z - u.z * v.x);
  const r = Math.hypot(u.x, u.z) * Math.hypot(v.x, v.z) * Math.hypot(b.x - a.x, b.z - a.z) / Math.max(2 * cross, 1e-9);
  return Math.min(20.1, Math.sqrt(1.9 * 9.81 * r));
});
for (let k = 0; k < 2 * n; k++) { const i = k % n, j = (i + 1) % n; V[j] = Math.min(V[j], Math.sqrt(V[i] ** 2 + 2 * 4 * (s[i + 1] - s[i]))); }
for (let k = 2 * n; k > 0; k--) { const i = k % n, j = (i - 1 + n) % n; V[j] = Math.min(V[j], Math.sqrt(V[i] ** 2 + 2 * 5 * (s[j + 1] - s[j]))); }

function sample(d) {                       // position and speed at distance d along the lap
  d = ((d % LAP) + LAP) % LAP;
  let lo = 0, hi = n;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s[m] <= d) lo = m; else hi = m; }
  const f = (d - s[lo]) / (s[lo + 1] - s[lo]);
  return { p: P[lo].clone().lerp(P[(lo + 1) % n], f), v: V[lo] };
}

// ---- modes
let mode = 'orbit', dist = 0, paused = false, roof = [];
const EYE = 0.9;
function setMode(m) {
  mode = m;
  for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', b.dataset.mode === m);
  $('ridebar').hidden = m !== 'ride';
  orbit.enabled = m !== 'ride';
  camera.fov = fovFor(m);
  camera.near = m === 'ride' ? 0.08 : 1;               // a far near-plane avoids flicker from high up
  camera.up.set(0, 1, 0);
  const tall = Math.max(1, 0.9 / camera.aspect);      // step back on narrow screens
  if (m === 'orbit') { camera.position.set(52 * tall, 50 * tall, 58 * tall); orbit.target.set(0, 0, 0); }
  if (m === 'top') { camera.position.set(0, 112 * tall, 0.01); orbit.target.set(0, 0, 0); }
  roof.forEach(o => (o.visible = m === 'ride'));
  camera.updateProjectionMatrix();
  orbit.update();
}
// keep a wide enough view when the screen is upright
function fovFor(m) {
  if (m !== 'ride') return 45;
  return Math.max(68, Math.min(95, 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(33)) / camera.aspect) * 180 / Math.PI));
}
function ride() {
  const a = sample(dist), look = sample(dist + 4.5);
  camera.position.set(a.p.x, a.p.y + EYE, a.p.z);
  camera.lookAt(look.p.x, look.p.y + EYE - 0.35, look.p.z);
  $('speed').textContent = Math.round(a.v * 2.23694) + ' mph';
  return a.v;
}
function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.fov = fovFor(mode);
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (mode === 'ride') { const v = ride(); if (!paused) dist += v * dt * Number($('rate').value); }
  else orbit.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

resize();
for (const b of document.querySelectorAll('[data-mode]')) b.onclick = () => setMode(b.dataset.mode);
const togglePause = () => { paused = !paused; $('pause').textContent = paused ? 'Play' : 'Pause'; };
$('pause').onclick = togglePause;
addEventListener('keydown', e => { if (e.code === 'Space' && mode === 'ride') { e.preventDefault(); togglePause(); } });

(async () => {
  try {
    window.createImageBitmap = undefined;              // load textures as plain images
    const glb = await unzip(b64('model'));
    new GLTFLoader().parse(glb, '', g => {
      g.scene.traverse(o => {
        if (!o.isMesh) return;
        if (o.material.map) o.material.map.anisotropy = 8;
        if (/^BUILDING_(CEILING|LAMPS|JOISTS)/.test(o.name)) roof.push(o);
      });
      scene.add(g.scene);
      $('loading').remove();
      setMode('orbit');
      requestAnimationFrame(frame);
      window.viewer = { setMode, seek: d => { dist = d; paused = true; }, camera, orbit, roof: v => roof.forEach(o => (o.visible = v)), LAP };
    }, err => ($('loading').textContent = 'Could not read the model: ' + err.message));
  } catch (err) {
    $('loading').textContent = 'This viewer needs a current browser with WebGL. ' + err.message;
  }
})();
