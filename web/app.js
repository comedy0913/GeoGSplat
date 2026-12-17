import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

const element = id => document.getElementById(id);
const select = element('example');
const mode = element('display');
const size = element('size');
const status = element('status');
const runButton = element('infer');
const surface = element('viewer');
const placeholder = element('placeholder');
const cases = new Map();
let result = null;
let viewport = null;
let active = null;

function showImages(container, urls, description) {
  container.replaceChildren(...urls.map((url, index) => {
    const picture = document.createElement('img');
    picture.src = url;
    picture.alt = `${description} ${index + 1}`;
    return picture;
  }));
}

function dispose(object) {
  object?.dispose?.();
  object?.geometry?.dispose();
  object?.material?.dispose();
}

function clearObject() {
  if (!active) return;
  viewport.scene.remove(active);
  dispose(active);
  active = null;
  viewport.draw();
}

function createViewport() {
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  surface.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#161b24');
  const camera = new THREE.PerspectiveCamera(50, 1, 0.001, 150);
  camera.up.set(0, -1, 0);
  let scheduled = false;
  const draw = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      renderer.render(scene, camera);
    });
  };
  scene.add(new SparkRenderer({ renderer, enableLod: false, onDirty: draw, sortRadial: false }));
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.minDistance = 0.005;
  controls.addEventListener('change', draw);
  const resize = () => {
    const width = Math.max(1, surface.clientWidth);
    const height = Math.max(1, surface.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    draw();
  };
  new ResizeObserver(resize).observe(surface);
  resize();
  return { scene, camera, controls, draw };
}

function resetView() {
  if (!viewport || !result) return;
  viewport.camera.position.fromArray(result.view.position);
  viewport.controls.target.fromArray(result.view.target);
  viewport.controls.update();
  viewport.draw();
}

async function loadPoints(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Could not load the point cloud.');
  const bytes = await response.arrayBuffer();
  const header = new TextDecoder().decode(bytes.slice(0, 512));
  const end = header.indexOf('end_header\n');
  const count = Number(header.match(/element vertex (\d+)/)?.[1]);
  const start = end + 'end_header\n'.length;
  if (end < 0 || !count || bytes.byteLength !== start + count * 15) {
    throw new Error('Unexpected point cloud format.');
  }
  const view = new DataView(bytes);
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  for (let index = 0; index < count; index += 1) {
    const offset = start + index * 15;
    for (let channel = 0; channel < 3; channel += 1) {
      positions[index * 3 + channel] = view.getFloat32(offset + channel * 4, true);
      colors[index * 3 + channel] = view.getUint8(offset + 12 + channel) / 255;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const material = new THREE.PointsMaterial({ size: Number(size.value), vertexColors: true });
  return new THREE.Points(geometry, material);
}

async function showObject(reset = false) {
  const current = result;
  const choice = mode.value;
  if (!viewport) viewport = createViewport();
  let object;
  if (choice === 'gaussians.ply') {
    object = new SplatMesh({ url: current.files[choice], extSplats: true, enableLod: false, lod: false, nonLod: true });
    await object.initialized;
    object.splats?.setMaxSh(3);
  } else {
    object = await loadPoints(current.files[choice]);
  }
  if (result !== current || choice !== mode.value) {
    dispose(object);
    return;
  }
  clearObject();
  active = object;
  viewport.scene.add(object);
  if (reset) resetView();
  size.disabled = !object.isPoints;
  placeholder.hidden = true;
  viewport.draw();
}

function showSelected() {
  result = null;
  clearObject();
  showImages(element('inputs'), cases.get(select.value).images, 'Input view');
  element('renders').hidden = element('downloads').hidden = true;
  mode.disabled = size.disabled = element('reset').disabled = true;
  placeholder.textContent = 'Choose an example and run inference.';
  placeholder.hidden = false;
  status.textContent = 'Ready.';
}

async function infer() {
  showSelected();
  runButton.disabled = select.disabled = true;
  status.textContent = 'Running inference…';
  try {
    const response = await fetch('/api/infer', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ example: select.value }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error);
    result = body;
    for (const link of element('downloads').querySelectorAll('a')) link.href = result.files[link.dataset.file];
    showImages(element('renders').querySelector('.images'), result.renders, 'Rendered view');
    element('renders').hidden = element('downloads').hidden = false;
    mode.value = 'gaussians.ply';
    status.textContent = 'Loading Gaussian PLY…';
    try {
      await showObject(true);
      mode.disabled = element('reset').disabled = false;
    } catch (error) {
      placeholder.textContent = 'Interactive view unavailable. Rendered views and downloads are still available.';
      console.error(error);
    }
    const stats = result.stats;
    status.textContent = `Inference complete · ${stats.input_views} views · ${stats.gaussians.toLocaleString('en-US')} Gaussians · ${stats.inference_seconds.toFixed(2)} s`;
  } catch (error) {
    status.textContent = error.message || 'Inference failed.';
  } finally {
    runButton.disabled = select.disabled = false;
  }
}

select.addEventListener('change', showSelected);
runButton.addEventListener('click', infer);
element('reset').addEventListener('click', resetView);
mode.addEventListener('change', () => showObject().catch(error => { status.textContent = error.message; }));
size.addEventListener('input', () => {
  if (!active?.isPoints) return;
  active.material.size = Number(size.value);
  viewport.draw();
});

try {
  const response = await fetch('/api/examples');
  if (!response.ok) throw new Error('Could not load the example catalog.');
  for (const item of await response.json()) {
    cases.set(item.id, item);
    select.add(new Option(`${item.title} · ${item.level} · ${item.input_views} views`, item.id));
  }
  select.disabled = runButton.disabled = false;
  showSelected();
} catch (error) {
  status.textContent = error.message;
}
