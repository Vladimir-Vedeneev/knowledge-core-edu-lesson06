import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type GraphNode = {
  id: string;
  kind: "document" | "section" | "chunk";
  label: string;
  area: string;
  document_id: string;
  version: string;
  section_path: string[];
  source_locator: string;
  token_estimate?: number;
};

export type GraphEdge = { source: string; target: string; kind: "contains" | "duplicate" };
type Position = { node: GraphNode; point: THREE.Vector3; color: THREE.Color };

export type SceneMarks = {
  selected?: string;
  retrieved: ReadonlySet<string>;
  context: ReadonlySet<string>;
};

export type GraphScene = {
  setMarks: (marks: SceneMarks) => void;
  setReducedMotion: (reduced: boolean) => void;
  zoom: (factor: number) => void;
  reset: () => void;
  dispose: () => void;
};

const palette = [0x77e5d0, 0x8eabff, 0xc1a3ff, 0x67c9f0, 0x91d7c3, 0xe1ac84];
const sizes = { document: 0.48, section: 0.145, chunk: 0.10 };
const goldenAngle = Math.PI * (3 - Math.sqrt(5));
const contextColor = new THREE.Color(0xf1ffac);
const retrievalColor = new THREE.Color(0xd495ff);
const selectionColor = new THREE.Color(0xe9ffff);

function layout(nodes: readonly GraphNode[], edges: readonly GraphEdge[], areas: readonly string[]) {
  const groups = new Map<string, GraphNode[]>();
  for (const node of nodes) {
    const group = groups.get(node.document_id);
    if (group) group.push(node);
    else groups.set(node.document_id, [node]);
  }
  const documents = Array.from(groups.values()).sort((a, b) =>
    areas.indexOf(a[0].area) - areas.indexOf(b[0].area) || a[0].document_id.localeCompare(b[0].document_id));
  const parentByChild = new Map(edges.filter((edge) => edge.kind === "contains").map((edge) => [edge.target, edge.source]));
  const result = new Map<string, Position>();

  for (const [index, group] of documents.entries()) {
    const angle = index * goldenAngle + 0.64;
    const radius = documents.length === 1 ? 0 : 4.2 + Math.sqrt(documents.length) * 1.25;
    const latitude = 1 - 2 * (index + 0.5) / documents.length;
    const horizontal = Math.sqrt(Math.max(0, 1 - latitude * latitude));
    const hub = new THREE.Vector3(Math.cos(angle) * horizontal * radius * 1.28, latitude * radius * 0.94, Math.sin(angle) * horizontal * radius * 0.86);
    const color = new THREE.Color(palette[Math.max(0, areas.indexOf(group[0].area)) % palette.length]);
    const chunks = group.filter((node) => node.kind === "chunk");
    const sections = group.filter((node) => node.kind === "section");
    const document = group.find((node) => node.kind === "document");
    if (document) result.set(document.id, { node: document, point: hub, color });

    const sectionRadius = Math.min(4.3, 1.5 + Math.sqrt(sections.length) * 0.35);
    for (const [order, node] of sections.entries()) {
      const bearing = angle + order * goldenAngle;
      const radius = sectionRadius * Math.sqrt((order + 1) / Math.max(2, sections.length));
      const point = hub.clone().add(new THREE.Vector3(
        Math.cos(bearing) * radius * 1.24, Math.sin(bearing) * radius * 0.92, Math.sin(bearing * 0.62) * radius * 0.64,
      ));
      result.set(node.id, { node, point, color });
    }

    const siblings = new Map<string | undefined, number>();
    for (const node of chunks) {
      const parent = parentByChild.get(node.id);
      const order = siblings.get(parent) ?? 0;
      siblings.set(parent, order + 1);
      const home = (parent && result.get(parent)) || undefined;
      const center = home?.point ?? hub;
      const bearing = Math.atan2(center.y - hub.y, center.x - hub.x) + order * goldenAngle;
      const radius = 0.53 + Math.sqrt(order) * 0.35;
      const point = center.clone().add(new THREE.Vector3(Math.cos(bearing) * radius,
        Math.sin(bearing) * radius, (order % 2 === 0 ? 1 : -1) * (0.33 + order * 0.075)));
      result.set(node.id, { node, point, color });
    }
  }
  return result;
}

function createEdges(positions: ReadonlyMap<string, Position>, edges: readonly GraphEdge[]) {
  const memberships: number[] = [];
  const membershipColors: number[] = [];
  const repeats: number[] = [];
  const color = new THREE.Color();
  for (const edge of edges) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) continue;
    if (edge.kind === "duplicate") {
      repeats.push(...source.point.toArray(), ...target.point.toArray());
      continue;
    }
    memberships.push(...source.point.toArray(), ...target.point.toArray());
    color.copy(target.color).multiplyScalar(target.node.kind === "chunk" ? 0.70 : 0.93);
    membershipColors.push(...color.toArray(), ...target.color.toArray());
  }
  const membershipGeometry = new THREE.BufferGeometry();
  membershipGeometry.setAttribute("position", new THREE.Float32BufferAttribute(memberships, 3));
  membershipGeometry.setAttribute("color", new THREE.Float32BufferAttribute(membershipColors, 3));
  const membership = new THREE.LineSegments(membershipGeometry, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.29, depthWrite: false,
  }));
  membership.frustumCulled = false;

  const repeatedGeometry = new THREE.BufferGeometry();
  repeatedGeometry.setAttribute("position", new THREE.Float32BufferAttribute(repeats, 3));
  const repeated = new THREE.LineSegments(repeatedGeometry, new THREE.LineDashedMaterial({
    color: 0xf6bd64, transparent: true, opacity: 0.84, depthWrite: false, dashSize: 0.29, gapSize: 0.19,
  }));
  repeated.computeLineDistances();
  repeated.frustumCulled = false;
  return [membership, repeated] as const;
}

function glowTexture(): THREE.CanvasTexture {
  const image = document.createElement("canvas");
  image.width = 64;
  image.height = 64;
  const context = image.getContext("2d");
  if (context) {
    const gradient = context.createRadialGradient(32, 32, 0, 32, 32, 32);
    gradient.addColorStop(0, "rgba(255,255,255,.70)");
    gradient.addColorStop(0.25, "rgba(255,255,255,.28)");
    gradient.addColorStop(0.58, "rgba(255,255,255,.07)");
    gradient.addColorStop(1, "rgba(255,255,255,0)");
    context.fillStyle = gradient;
    context.fillRect(0, 0, 64, 64);
  }
  return new THREE.CanvasTexture(image);
}

export function mountGraphScene(
  host: HTMLElement, labelHost: HTMLElement, nodes: readonly GraphNode[], edges: readonly GraphEdge[],
  areas: readonly string[], options: { marks: SceneMarks; reducedMotion: boolean; pick: (id: string) => void; ready: (ready: boolean) => void },
): GraphScene {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  const canvas = renderer.domElement;
  canvas.dataset.testid = "graph-canvas";
  canvas.dataset.ready = "false";
  canvas.dataset.nodeCount = String(nodes.length);
  canvas.setAttribute("aria-hidden", "true");
  host.append(canvas);
  renderer.setClearColor(0x000000, 0);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(37, 1, 0.1, 340);
  const controls = new OrbitControls(camera, canvas);
  controls.dampingFactor = 0.12;
  controls.zoomSpeed = 0.8;
  controls.rotateSpeed = 0.55;
  controls.panSpeed = 0.65;
  const positions = layout(nodes, edges, areas);

  const ambient = new THREE.HemisphereLight(0xd2efff, 0x455a78, 2.4);
  const light = new THREE.DirectionalLight(0xcafaff, 2.6);
  light.position.set(-6, 14, 18);
  const rim = new THREE.DirectionalLight(0xa6a5ff, 1.4);
  rim.position.set(9, -2, -8);
  const links = createEdges(positions, edges);
  scene.add(ambient, light, rim, ...links);

  const entries = Array.from(positions.values());
  const nodeGeometry = new THREE.IcosahedronGeometry(1, 1);
  const nodeMaterial = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.43, metalness: 0.07 });
  const mesh = new THREE.InstancedMesh(nodeGeometry, nodeMaterial, entries.length);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  scene.add(mesh);

  const glow = glowTexture();
  const halos = new THREE.Group();
  scene.add(halos);
  const proxy = new THREE.Object3D();
  const baseColor = new THREE.Color();
  const labels = entries.filter(({ node }) => node.kind === "document").map(({ node, point, color }) => {
    const element = document.createElement("span");
    element.textContent = node.label;
    element.className = "kc-map-world-label";
    element.style.setProperty("--kc-node-color", `#${color.getHexString()}`);
    labelHost.append(element);
    return { element, point, id: node.id };
  });

  const bounds = new THREE.Box3().setFromPoints(entries.map(({ point }) => point));
  const center = bounds.isEmpty() ? new THREE.Vector3() : bounds.getCenter(new THREE.Vector3());
  const span = bounds.getSize(new THREE.Vector3());
  const initialDirection = new THREE.Vector3(0.15, 0.19, 1).normalize();
  const projected = new THREE.Vector3();
  let baseDistance = 1;
  let width = 0;
  let height = 0;
  let initialized = false;
  let ready = false;
  let dirty = true;
  let labelsDirty = true;
  let reduced = options.reducedMotion;
  let selected: string | undefined;

  function reset() {
    camera.position.copy(center).addScaledVector(initialDirection, baseDistance);
    controls.target.copy(center);
    // Turn damping off for one update to clear any motion left by the previous drag.
    controls.enableDamping = false;
    controls.update();
    camera.position.copy(center).addScaledVector(initialDirection, baseDistance);
    controls.target.copy(center);
    controls.update();
    controls.enableDamping = !reduced;
    updateCamera();
  }

  function updateCamera() {
    const distance = camera.position.distanceTo(controls.target);
    canvas.dataset.distance = distance.toFixed(4);
    canvas.dataset.zoom = (baseDistance / distance).toFixed(4);
    canvas.dataset.azimuth = controls.getAzimuthalAngle().toFixed(4);
    labelsDirty = true;
    dirty = true;
  }

  function resize() {
    width = host.clientWidth;
    height = host.clientHeight;
    if (!width || !height) return;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    const halfAngle = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const previousDistance = baseDistance;
    const labelRoom = width > 480 ? 0.91 : 0.92;
    baseDistance = Math.max(6, Math.max(span.y + 3.8, (span.x + 3.5) / camera.aspect) / (2 * halfAngle * labelRoom) + span.z / 3);
    controls.minDistance = Math.max(2.6, baseDistance * 0.20);
    controls.maxDistance = baseDistance * 2.9;
    if (initialized) {
      camera.position.sub(controls.target).multiplyScalar(baseDistance / previousDistance).add(controls.target);
      controls.update();
      updateCamera();
    } else {
      initialized = true;
      reset();
    }
  }

  function placeLabels() {
    const occupied: { x: number; y: number; w: number }[] = [];
    const ordered = labels.slice().sort((a, b) => Number(b.id === selected) - Number(a.id === selected));
    for (const { element, point, id } of ordered) {
      projected.copy(point).project(camera);
      const x = (projected.x + 1) * width / 2;
      const y = (1 - projected.y) * height / 2;
      const w = element.offsetWidth;
      const overlaps = occupied.some((box) => Math.abs(y - box.y) < 25 && Math.abs(x - box.x) < (box.w + w) / 2 + 6);
      const fits = projected.z >= -1 && projected.z <= 1 && x - w / 2 > 7 && x + w / 2 < width - 7 && y > 36 && y < height - 43;
      element.style.visibility = fits && !overlaps ? "visible" : "hidden";
      if (fits && !overlaps) occupied.push({ x, y, w });
      element.style.transform = `translate3d(${Math.round(x)}px,${Math.round(y)}px,0) translate(-50%, -145%)`;
      element.dataset.selected = String(id === selected);
      element.dataset.nodeId = id;
      element.dataset.sceneX = x.toFixed(2);
      element.dataset.sceneY = y.toFixed(2);
    }
  }

  function setMarks(marks: SceneMarks) {
    selected = marks.selected;
    canvas.dataset.selectedId = selected ?? "";
    for (const halo of [...halos.children] as THREE.Sprite[]) {
      halo.material.dispose();
      halos.remove(halo);
    }
    for (const [index, { node, point, color }] of entries.entries()) {
      const inContext = marks.context.has(node.id);
      const inRetrieval = marks.retrieved.has(node.id);
      const chosen = node.id === selected;
      const radius = Math.max(sizes[node.kind], inContext ? 0.27 : inRetrieval ? 0.20 : 0) * (chosen ? 1.26 : 1);
      const hue = inContext ? contextColor : inRetrieval ? retrievalColor : chosen ? selectionColor : color;
      baseColor.copy(hue);
      if (!chosen && !inContext && !inRetrieval) baseColor.multiplyScalar(node.kind === "section" ? 0.46 : node.kind === "chunk" ? 0.31 : 0.78);
      proxy.position.copy(point);
      proxy.scale.setScalar(radius);
      proxy.updateMatrix();
      mesh.setMatrixAt(index, proxy.matrix);
      mesh.setColorAt(index, baseColor);
      if (node.kind === "document" || inContext || inRetrieval || chosen) {
        const material = new THREE.SpriteMaterial({ map: glow, color: hue, transparent: true, opacity: 0.8,
          blending: THREE.AdditiveBlending, depthWrite: false });
        const halo = new THREE.Sprite(material);
        halo.scale.setScalar(Math.max(radius * 5.2, chosen ? 1.2 : 0));
        halo.position.copy(point);
        halos.add(halo);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    if (entries.length) mesh.computeBoundingSphere();
    labelsDirty = true;
    dirty = true;
  }

  function setReducedMotion(value: boolean) {
    if (initialized && value && !reduced) {
      const position = camera.position.clone();
      const target = controls.target.clone();
      controls.enableDamping = false;
      controls.update();
      camera.position.copy(position);
      controls.target.copy(target);
      controls.update();
    }
    reduced = value;
    controls.enableDamping = !reduced;
    canvas.dataset.reducedMotion = String(reduced);
    dirty = true;
  }

  const down = new THREE.Vector2();
  let pressed: number | undefined;
  const raycaster = new THREE.Raycaster();
  function pointerDown(event: PointerEvent) {
    if (!event.isPrimary) {
      pressed = undefined;
      return;
    }
    if (event.button !== 0) return;
    pressed = event.pointerId;
    down.set(event.clientX, event.clientY);
  }
  function cancelPointer() { pressed = undefined; }
  function pointerUp(event: PointerEvent) {
    if (pressed !== event.pointerId) return;
    pressed = undefined;
    if (down.distanceTo(new THREE.Vector2(event.clientX, event.clientY)) > 6 || !ready) return;
    const area = canvas.getBoundingClientRect();
    if (!area.width || !area.height) return;
    raycaster.setFromCamera(new THREE.Vector2((event.clientX - area.left) / area.width * 2 - 1,
      1 - (event.clientY - area.top) / area.height * 2), camera);
    if (!entries.length) return;
    const hit = raycaster.intersectObject(mesh)[0]?.instanceId;
    if (hit !== undefined) options.pick(entries[hit].node.id);
  }

  function setReady(value: boolean) {
    if (ready === value) return;
    ready = value;
    canvas.dataset.ready = String(value);
    options.ready(value);
  }
  function loseContext(event: Event) {
    event.preventDefault();
    if (ready) setReady(false);
    else options.ready(false);
  }
  function restoreContext() { dirty = true; labelsDirty = true; }

  controls.addEventListener("change", updateCamera);
  canvas.addEventListener("pointerdown", pointerDown);
  canvas.addEventListener("pointerup", pointerUp);
  canvas.addEventListener("pointercancel", cancelPointer);
  canvas.addEventListener("webglcontextlost", loseContext);
  canvas.addEventListener("webglcontextrestored", restoreContext);
  const observer = new ResizeObserver(resize);
  observer.observe(host);

  setMarks(options.marks);
  setReducedMotion(options.reducedMotion);
  resize();
  renderer.setAnimationLoop((time) => {
    if (!width || !height || renderer.getContext().isContextLost()) return;
    if (controls.enableDamping) controls.update();
    if (reduced && !dirty) return;
    const opacity = reduced ? 0.82 : 0.80 + 0.13 * Math.sin(time / 1150);
    for (const halo of halos.children as THREE.Sprite[]) halo.material.opacity = opacity;
    renderer.render(scene, camera);
    if (labelsDirty) placeLabels();
    setReady(true);
    labelsDirty = false;
    dirty = false;
  });

  return {
    setMarks,
    setReducedMotion,
    reset,
    zoom(factor) {
      const distance = camera.position.distanceTo(controls.target);
      const next = THREE.MathUtils.clamp(distance / factor, controls.minDistance, controls.maxDistance);
      camera.position.sub(controls.target).multiplyScalar(next / distance).add(controls.target);
      controls.update();
      updateCamera();
    },
    dispose() {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      controls.removeEventListener("change", updateCamera);
      canvas.removeEventListener("pointerdown", pointerDown);
      canvas.removeEventListener("pointerup", pointerUp);
      canvas.removeEventListener("pointercancel", cancelPointer);
      canvas.removeEventListener("webglcontextlost", loseContext);
      canvas.removeEventListener("webglcontextrestored", restoreContext);
      for (const line of links) {
        line.geometry.dispose();
        line.material.dispose();
      }
      for (const halo of halos.children as THREE.Sprite[]) halo.material.dispose();
      nodeGeometry.dispose();
      nodeMaterial.dispose();
      mesh.dispose();
      glow.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
      labelHost.replaceChildren();
    },
  };
}
