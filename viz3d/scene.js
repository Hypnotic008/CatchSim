// Super Heavy V3 return-and-catch: 3-D renderer.
//
// Reads the mission exported by quatsim/export3d.py (window.MISSION, or
// data/mission.json) and renders it. Two modes:
//   ?render=1   frame-exact stepping for video export (see render.mjs)
//   default     interactive: play / pause / scrub, optional free camera
//
// Frames: Three.js is Y-up. The exporter maps sim ENU (x east, y north,
// z up) to three (x, z, -y). The booster is modelled in BODY axes (nose +X,
// third grid fin +Z) and oriented with the exported quaternion directly.

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const params = new URLSearchParams(location.search);
const RENDER = params.has('render');
const R_EARTH = 6371000.0;
const L_BOOSTER = 72.3, R_BOOSTER = 4.5, COM_FRAC = 0.40;
const AFT_X = -COM_FRAC * L_BOOSTER, NOSE_X = (1 - COM_FRAC) * L_BOOSTER;
// Body stations follow the CFD model (rocketcfd vehicles/super_heavy.py, from
// the photo-measured V3 dimensions): x0 = outer-ring nozzle exits = AFT_X,
// hull from x0 + 2.75 (skirt) to x0 + 68.3 (tank top); above it the forward
// dome sits inside the open hot-staging truss up to the nose (x0 + 72.3).
const X0 = AFT_X;
const TOP_X = X0 + 68.3;
// Grid fins: 3.5 m wide, 4.2 m reach, 0.5 m deep, mid-depth at x0 + 65.35.
const FIN_X = X0 + 65.35;                              // fin mid-depth, body axis
const HARDPOINT_ABOVE_COM = FIN_X - 2.8;               // arms close here
const SUN_DIR = new THREE.Vector3(0.55, 0.42, 0.72).normalize();

const M = window.MISSION || await (await fetch('./data/mission.json')).json();
const N = M.t.length;
const TARGET = new THREE.Vector3(...M.target);          // CoM at the catch
// Tower frame. Everything about the tower (lattice, carriage, chopsticks,
// pad apron, catch cameras) is built facing +X and rotated as one rig to the
// exported arm heading: Tower 1 opens east to the Gulf, Tower 2 opens
// south-southwest, so the returning booster comes in across its arms.
const TWR = M.tower || { facing_deg: 90.0, standoff: 24.0, number: 1 };
const TOWER_HEADING = THREE.MathUtils.degToRad(TWR.facing_deg);
// sim (x east, y north) -> three (x, -z): +X local maps to (sin h, 0, -cos h)
const TOWER_ROT = Math.atan2(Math.cos(TOWER_HEADING), Math.sin(TOWER_HEADING));
const TOWER_X = -TWR.standoff;                          // tower centre, tower-local
const ARM_Y = TARGET.y + HARDPOINT_ABOVE_COM;
const _Y = new THREE.Vector3(0, 1, 0);
// tower-local (along the arms, up, across) -> world, origin under the catch point
const towerWorld = (a, y, c) => new THREE.Vector3(a, y, c).applyAxisAngle(_Y, TOWER_ROT)
  .add(new THREE.Vector3(TARGET.x, 0, TARGET.z));
const PAD_C = towerWorld(-15.0, 0, 0);

// ---------------------------------------------------------------------------
// state interpolation

const _q0 = new THREE.Quaternion(), _q1 = new THREE.Quaternion();
function sampleIndex(t) {
  let lo = 0, hi = N - 1;
  if (t <= M.t[0]) return [0, 0];
  if (t >= M.t[hi]) return [hi, 0];
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (M.t[mid] <= t) lo = mid; else hi = mid; }
  return [lo, (t - M.t[lo]) / (M.t[lo + 1] - M.t[lo])];
}
function stateAt(t) {
  const [i, f] = sampleIndex(t);
  const j = Math.min(i + 1, N - 1);
  const p = new THREE.Vector3(
    M.p[3 * i] + f * (M.p[3 * j] - M.p[3 * i]),
    M.p[3 * i + 1] + f * (M.p[3 * j + 1] - M.p[3 * i + 1]),
    M.p[3 * i + 2] + f * (M.p[3 * j + 2] - M.p[3 * i + 2]));
  const v = new THREE.Vector3(
    M.v[3 * i] + f * (M.v[3 * j] - M.v[3 * i]),
    M.v[3 * i + 1] + f * (M.v[3 * j + 1] - M.v[3 * i + 1]),
    M.v[3 * i + 2] + f * (M.v[3 * j + 2] - M.v[3 * i + 2]));
  _q0.set(M.q[4 * i], M.q[4 * i + 1], M.q[4 * i + 2], M.q[4 * i + 3]);
  _q1.set(M.q[4 * j], M.q[4 * j + 1], M.q[4 * j + 2], M.q[4 * j + 3]);
  const q = new THREE.Quaternion().slerpQuaternions(_q0, _q1, f);
  const k = f < 0.5 ? i : j;
  // the final logged sample carries throttle 0; hold the last burn state
  const last = i >= N - 2;
  const fins = M.fins ? [0, 1, 2].map((c) => M.fins[3 * i + c] + f * (M.fins[3 * j + c] - M.fins[3 * i + c])) : [0, 0, 0];
  return { t, i: k, p, v, q, fins, phase: M.phase[last ? N - 2 : k],
           throttle: last ? 0 : M.throttle[k], n: last ? 0 : M.n_lit[k],
           prop: M.prop[k], tilt: M.tilt[k] };
}

// ---------------------------------------------------------------------------
// renderer

const W = RENDER ? 1920 : window.innerWidth, H = RENDER ? 1080 : window.innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true,
                                           preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(1);
renderer.setSize(W, H);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.getElementById('view').appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, W / H, 0.5, 5.0e7);

// shared noise GLSL
const NOISE = /* glsl */`
  float hash12(vec2 p){ vec3 p3=fract(vec3(p.xyx)*.1031); p3+=dot(p3,p3.yzx+33.33); return fract((p3.x+p3.y)*p3.z); }
  float vnoise(vec2 p){ vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.-2.*f);
    return mix(mix(hash12(i),hash12(i+vec2(1,0)),u.x), mix(hash12(i+vec2(0,1)),hash12(i+vec2(1,1)),u.x), u.y); }
  float fbm(vec2 p){ float a=.5, s=0.; for(int k=0;k<6;k++){ s+=a*vnoise(p); p=p*2.03+17.1; a*=.5; } return s; }
`;

// ---------------------------------------------------------------------------
// sky

const skyUniforms = { camAlt: { value: 0 }, sunDir: { value: SUN_DIR }, camPos: { value: new THREE.Vector3() } };
const skyMat = new THREE.ShaderMaterial({
  uniforms: skyUniforms, side: THREE.BackSide, depthWrite: false,
  vertexShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_vertex>
    varying vec3 vW;
    void main(){ vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz;
      gl_Position = projectionMatrix*viewMatrix*w;
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_fragment>
    uniform float camAlt; uniform vec3 sunDir; uniform vec3 camPos;
    varying vec3 vW;
    ${NOISE}
    void main(){
      #include <logdepthbuf_fragment>
      vec3 d = normalize(vW - camPos);
      float R = ${R_EARTH.toFixed(1)};
      float dip = acos(clamp(R/(R+max(camAlt,0.)),0.,1.));      // horizon depression
      float e = asin(clamp(d.y,-1.,1.)) + dip;                   // elevation above horizon
      float space = smoothstep(12000., 75000., camAlt);
      vec3 zen = mix(vec3(0.09,0.25,0.58), vec3(0.0,0.0,0.004), space);
      vec3 hor = mix(vec3(0.66,0.76,0.88), vec3(0.28,0.46,0.78), smoothstep(8000.,70000.,camAlt));
      float band = mix(0.55, 0.08, space);                       // limb thins with altitude
      float f = pow(clamp(e/band,0.,1.), mix(0.45,0.7,space));
      vec3 col = mix(hor, zen, f);
      col *= mix(1.0, 0.65, smoothstep(0.0, 0.03, -e));          // below horizon (hidden by Earth)
      // thin cirrus, visible from the ground, gone by the stratosphere
      vec2 cp = d.xz / max(d.y, 0.06) * 3.0;
      float ci = smoothstep(0.55, 0.85, fbm(cp*0.35 + vec2(4.,1.)) * 0.8 + fbm(cp*2.2) * 0.35);
      col = mix(col, vec3(0.95,0.96,0.98), ci * 0.45 * smoothstep(0.02, 0.25, e) * (1. - smoothstep(6000., 16000., camAlt)));
      float mu = max(dot(d, sunDir), 0.);
      col += vec3(1.0,0.93,0.82) * (pow(mu, 2400.)*60. + pow(mu, 60.)*0.35*(1.-space) + pow(mu,8.)*0.08*(1.-space));
      // stars, only where the sky is dark
      vec2 sp = vec2(atan(d.z,d.x)*1400., asin(d.y)*1400.);
      float st = step(0.99965, hash12(floor(sp))) * pow(hash12(floor(sp)+7.), 3.);
      col += vec3(st) * space * smoothstep(0.02, 0.2, e) * 0.8;
      gl_FragColor = vec4(col, 1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const sky = new THREE.Mesh(new THREE.SphereGeometry(4.0e7, 64, 32), skyMat);
sky.renderOrder = -2;
scene.add(sky);

// ---------------------------------------------------------------------------
// Earth: a polar grid centred on the pad, exact on the sphere, fine near the
// tower and coarse at the horizon.

function earthGeometry() {
  const rings = [0];
  let s = 4.0;
  while (s < 2.6e6) { rings.push(s); s *= 1.055; }
  const segs = 384;
  const pos = [], idx = [];
  for (let i = 0; i < rings.length; i++) {
    const th = rings[i] / R_EARTH;
    for (let j = 0; j <= segs; j++) {
      const ph = (j / segs) * Math.PI * 2;
      pos.push(R_EARTH * Math.sin(th) * Math.cos(ph),
               -R_EARTH * (1 - Math.cos(th)),
               R_EARTH * Math.sin(th) * Math.sin(ph));
    }
  }
  const row = segs + 1;
  for (let i = 0; i < rings.length - 1; i++)
    for (let j = 0; j < segs; j++) {
      const a = i * row + j, b = a + 1, c = a + row, d = c + 1;
      idx.push(a, b, c, b, d, c);                 // counter-clockwise seen from above
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}

const earthUniforms = { sunDir: { value: SUN_DIR }, camPos: { value: new THREE.Vector3() },
                        camAlt: { value: 0 }, tgt: { value: TARGET.clone() } };
const earthMat = new THREE.ShaderMaterial({
  uniforms: earthUniforms,
  vertexShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_vertex>
    varying vec3 vW;
    void main(){ vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz;
      gl_Position = projectionMatrix*viewMatrix*w;
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_fragment>
    uniform vec3 sunDir, camPos, tgt; uniform float camAlt;
    #define DEBUG_EARTH ${params.has('debugearth') ? '1.0' : '0.0'}
    varying vec3 vW;
    ${NOISE}
    float coastX(float z){ return 380. + 160.*sin(z/2600.) + 90.*sin(z/760.+1.3) + 140.*(fbm(vec2(z/1800., 3.1))-.5); }
    void main(){
      #include <logdepthbuf_fragment>
      float R = ${R_EARTH.toFixed(1)};
      vec3 n = normalize(vW - vec3(0.,-R,0.));
      vec2 q = vW.xz;
      float dist = length(vW - camPos);
      float cx = coastX(q.y);
      float sea = smoothstep(cx-6., cx+6., q.x);
      // land: beach strip, then mud flats, scrub and tidal lagoons
      float n1 = fbm(q/900.), n2 = fbm(q/140.+5.), n3 = fbm(q/7000.+11.);
      vec3 sand = vec3(0.78,0.71,0.57);
      vec3 flats = mix(vec3(0.46,0.42,0.33), vec3(0.34,0.37,0.24), n1);
      vec3 scrub = mix(vec3(0.21,0.26,0.14), vec3(0.36,0.35,0.24), n2);
      vec3 land = mix(flats, scrub, smoothstep(.35,.75,n3+.25*n2));
      float beach = 1. - smoothstep(0., 90., cx - q.x);
      land = mix(land, sand, beach);
      float lagoon = smoothstep(.62,.66, n1*.7+n3*.5) * (1.-beach) * step(q.x, cx-200.);
      land = mix(land, vec3(0.20,0.30,0.33), lagoon);
      // pad: concrete apron around the tower and launch mount, access road
      float pad = 1. - smoothstep(150., 165., length(q - vec2(${PAD_C.x.toFixed(2)}, ${PAD_C.z.toFixed(2)})));
      land = mix(land, vec3(0.62,0.62,0.60) * (0.92+0.08*n2), pad);
      float road = (1.-smoothstep(4., 6., abs(q.y + 0.018*q.x*0. - 60.))) * step(q.x, tgt.x-150.) * step(-2600., q.x);
      land = mix(land, vec3(0.28,0.28,0.29), road);
      // water
      vec3 V = normalize(camPos - vW);
      float waves = fbm(q/35. + 3.) - .5;
      vec3 nw = normalize(n + vec3(waves, 0., fbm(q/35.+9.)-.5) * 0.06 * exp(-dist/6000.));
      float fres = pow(1. - max(dot(nw, V), 0.), 5.);
      vec3 deep = mix(vec3(0.012,0.055,0.12), vec3(0.05,0.20,0.25), smoothstep(0., 900., cx + 900. - q.x));
      float shore = 1. - smoothstep(0., 40., q.x - cx);
      vec3 water = mix(deep, vec3(0.75,0.80,0.78), shore*.55*(.6+.4*waves));
      float diff = max(dot(n, sunDir), 0.)*0.88 + 0.16;
      vec3 col = mix(land*diff, water*(0.35+0.65*diff) + vec3(0.45,0.58,0.72)*fres*0.45, sea);
      float glint = pow(max(dot(reflect(-V, nw), sunDir), 0.), 350.) * sea;
      col += vec3(1.,0.95,0.85) * glint * 5.;
      // fair-weather cumulus field, seen from altitude (flat layer: faded out
      // for low cameras, where it would read as paint on the ground)
      vec2 cq = q + vec2(-3200., 1800.);
      float cov = smoothstep(0.50, 0.78, fbm(cq/5200.) * 0.75 + fbm(cq/1300.) * 0.45);
      cov *= smoothstep(0.30, 0.55, fbm(cq/40000. + 2.));
      float shade = 0.78 + 0.22*fbm(cq/600. + 4.);
      vec3 cloud = vec3(1.0,0.99,0.97) * shade * (0.55 + 0.5*max(dot(n,sunDir),0.));
      float cloudFade = smoothstep(2500., 9000., camAlt);
      col = mix(col, cloud, cov * cloudFade);
      // aerial perspective through an exponential atmosphere
      float Hs = 8000., beta = 1./60000.;
      float h0 = max(dot(vW - vec3(0.,-R,0.), n) - R, 0.), hc = max(camAlt, 0.);
      float dh = hc - h0;
      float tau = abs(dh) > 50. ? beta*dist*Hs/dh*(exp(-h0/Hs)-exp(-hc/Hs)) : beta*dist*exp(-hc/Hs);
      float haze = 1. - exp(-max(tau,0.));
      vec3 hazeCol = mix(vec3(0.66,0.75,0.86), vec3(0.36,0.50,0.76), smoothstep(8000.,70000.,camAlt));
      hazeCol += vec3(1.,0.9,0.75) * pow(max(dot(-V, sunDir),0.), 12.) * 0.25;
      col = mix(col, hazeCol, haze);
      gl_FragColor = vec4(col, 1.);
      if (DEBUG_EARTH > 0.5) gl_FragColor = vec4(1.,0.,0.,1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const earth = new THREE.Mesh(earthGeometry(), earthMat);
earth.renderOrder = -1;
earth.frustumCulled = false;
scene.add(earth);

// ---------------------------------------------------------------------------
// lights and environment

const sun = new THREE.DirectionalLight(0xfff1dc, 3.2);
sun.position.copy(SUN_DIR).multiplyScalar(1000);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -140, right: 140, top: 140, bottom: -140, near: 1, far: 3000 });
sun.shadow.bias = -0.0004;
scene.add(sun, sun.target);
scene.add(new THREE.HemisphereLight(0xbfd4ee, 0x6b5f4e, 0.55));

function makeEnvMap() {
  const envScene = new THREE.Scene();
  const eMat = skyMat.clone();
  eMat.uniforms = THREE.UniformsUtils.clone(skyUniforms);
  eMat.uniforms.camAlt.value = 200;
  const s = new THREE.Mesh(new THREE.SphereGeometry(500, 32, 16), eMat);
  envScene.add(s);
  const ground = new THREE.Mesh(new THREE.CircleGeometry(480, 32).rotateX(-Math.PI / 2),
                                new THREE.MeshBasicMaterial({ color: 0x8a8884 }));
  ground.position.y = -30;
  envScene.add(ground);
  const pm = new THREE.PMREMGenerator(renderer);
  const rt = pm.fromScene(envScene, 0.02);
  pm.dispose();
  return rt.texture;
}
scene.environment = makeEnvMap();
scene.environmentIntensity = 0.9;

// ---------------------------------------------------------------------------
// booster

function steelTexture() {
  const w = 2048, h = 1024, c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  // v (canvas y) runs nose (top) -> aft (bottom) after the flip below
  const grd = g.createLinearGradient(0, 0, 0, h);
  // bright stainless, faintly heat-tinted toward the engines
  grd.addColorStop(0.0, '#e4e6e8'); grd.addColorStop(0.5, '#dcdee0');
  grd.addColorStop(0.82, '#cfcfcc'); grd.addColorStop(0.95, '#b9b4ad'); grd.addColorStop(1.0, '#a39b92');
  g.fillStyle = grd; g.fillRect(0, 0, w, h);
  // vertical sheen variation
  for (let x = 0; x < w; x += 2) {
    const a = 0.035 * Math.sin(x / 37) + 0.03 * Math.sin(x / 11.3) + (Math.random() - 0.5) * 0.03;
    g.fillStyle = a > 0 ? `rgba(255,255,255,${a})` : `rgba(0,0,0,${-a})`;
    g.fillRect(x, 0, 2, h);
  }
  // weld rings every ~1.8 m and staggered vertical seams
  const rows = Math.round(L_BOOSTER / 1.8);
  for (let r = 0; r < rows; r++) {
    const y = (r / rows) * h;
    g.fillStyle = 'rgba(70,68,66,0.28)'; g.fillRect(0, y, w, 1.4);
    g.fillStyle = 'rgba(255,255,255,0.18)'; g.fillRect(0, y + 1.6, w, 1);
    const off = (r % 2) * w / 12;
    for (let k = 0; k < 6; k++) { g.fillStyle = 'rgba(70,68,64,0.35)'; g.fillRect(off + k * w / 6, y, 1.4, h / rows); }
  }
  // soot streaks on the lower body
  for (let k = 0; k < 900; k++) {
    const x = Math.random() * w, len = h * (0.1 + 0.35 * Math.random());
    const y0 = h - len * (0.4 + 0.6 * Math.random());
    const sg = g.createLinearGradient(0, y0, 0, h);
    sg.addColorStop(0, 'rgba(40,32,26,0)'); sg.addColorStop(1, `rgba(40,32,26,${0.10 + 0.15 * Math.random()})`);
    g.fillStyle = sg; g.fillRect(x, y0, 1 + 3 * Math.random(), h - y0);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

// Grid fin mesh generated from the CFD fin parameters (viz3d/tools/
// gridfin_mesh.py: int16 mm, non-indexed triangles): 3.5 m wide, 4.2 m reach,
// 0.5 m deep, toothed on the face toward the engines. Fin-local axes: x along
// the body axis (centred on the depth), y tangential, z radial from the hull.
async function loadFinGeometry() {
  let buf;
  if (window.GRIDFIN_B64) {
    const bin = atob(window.GRIDFIN_B64);
    buf = new Uint8Array(bin.length);
    for (let k = 0; k < bin.length; k++) buf[k] = bin.charCodeAt(k);
    buf = buf.buffer;
  } else {
    buf = await (await fetch('./assets/gridfin_v3.i16')).arrayBuffer();
  }
  const i16 = new Int16Array(buf);
  const pos = new Float32Array(i16.length);
  for (let k = 0; k < i16.length; k++) pos[k] = i16[k] * 0.001;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.computeVertexNormals();                        // non-indexed: flat facets
  return g;
}
const FIN_GEO = await loadFinGeometry();
const finMat = new THREE.MeshStandardMaterial({ color: 0x2a2b2e, metalness: 0.65, roughness: 0.5,
                                                side: THREE.DoubleSide });
function gridFin() {
  const m = new THREE.Mesh(FIN_GEO, finMat);
  m.castShadow = true; m.receiveShadow = true;
  return m;
}

// Raptor 3 bell (CFD model: 0.65 m exit radius, 0.32 m at the throat end,
// 2.0 m long), from the top (y = 0) down to the exit (y = -2), bell-curved.
const BELL_LEN = 2.0;
function bellGeometry() {
  const pts = [];
  for (let k = 0; k <= 20; k++) { const u = k / 20; pts.push(new THREE.Vector2(0.32 + 0.33 * Math.pow(u, 0.62), -u * BELL_LEN)); }
  return new THREE.LatheGeometry(pts, 32);
}

const booster = new THREE.Group();
scene.add(booster);
const finMeshes = [];                           // deflect about their radial (local z) hinge axes
const steelMat = new THREE.MeshStandardMaterial({ map: steelTexture(), metalness: 0.7, roughness: 0.3,
                                                  envMapIntensity: 1.0 });
// Azimuths as in the CFD model's dimensions.md convention: 0 = rudder (middle)
// grid fin on body +Z, 90 / 270 = the catch-fin pair on -Y / +Y.
const azYZ = (deg, r) => [-r * Math.sin(THREE.MathUtils.degToRad(deg)), r * Math.cos(THREE.MathUtils.degToRad(deg))];
{
  const HULL0 = X0 + 2.75;
  const body = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER, R_BOOSTER, TOP_X - HULL0, 160, 1, true), steelMat);
  body.rotation.z = -Math.PI / 2;                   // cylinder Y -> body +X (top -> nose)
  body.position.x = (TOP_X + HULL0) / 2;
  body.castShadow = true; body.receiveShadow = true;
  booster.add(body);
  const lightSteel = new THREE.MeshStandardMaterial({ color: 0xd2d4d6, metalness: 0.9, roughness: 0.26 });
  const blackMat = new THREE.MeshStandardMaterial({ color: 0x141414, metalness: 0.35, roughness: 0.6 });
  const darkSlot = new THREE.MeshStandardMaterial({ color: 0x0c0c0c, metalness: 0.2, roughness: 0.8 });
  const put = (mesh, x, deg, r) => {                // place a mesh on the hull at (x, azimuth)
    const [y, z] = azYZ(deg, r);
    mesh.position.set(x, y, z);
    mesh.rotation.x = THREE.MathUtils.degToRad(deg);   // local +Z -> radial at this azimuth
    mesh.castShadow = true; mesh.receiveShadow = true;
    booster.add(mesh);
    return mesh;
  };
  // forward dome, rising inside the truss
  const dome = new THREE.Mesh(new THREE.SphereGeometry(R_BOOSTER - 0.05, 64, 16, 0, 2 * Math.PI, 0, Math.PI / 2),
                              lightSteel);
  dome.scale.set(1, 2.9 / R_BOOSTER, 1);            // 2.9 m rise
  dome.rotation.z = -Math.PI / 2; dome.position.x = TOP_X; dome.castShadow = true;
  booster.add(dome);
  // open hot-staging truss: a zig-zag of tubes between the tank rim and a top ring
  {
    const nV = 18, rr = R_BOOSTER - 0.1, tube = 0.13;
    const ringTop = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.22, 10, 160), lightSteel);
    ringTop.rotation.y = Math.PI / 2; ringTop.position.x = NOSE_X - 0.22; booster.add(ringTop);
    const ringBot = new THREE.Mesh(new THREE.TorusGeometry(R_BOOSTER - 0.02, 0.18, 10, 160), lightSteel);
    ringBot.rotation.y = Math.PI / 2; ringBot.position.x = TOP_X; booster.add(ringBot);
    const strutGeo = new THREE.CylinderGeometry(tube, tube, 1, 8);
    const mk = (a0, x0, a1, x1) => {
      const p0 = new THREE.Vector3(x0, rr * Math.sin(a0), rr * Math.cos(a0));
      const p1 = new THREE.Vector3(x1, rr * Math.sin(a1), rr * Math.cos(a1));
      const d = p1.clone().sub(p0);
      const m = new THREE.Mesh(strutGeo, lightSteel);
      m.scale.set(1, d.length(), 1);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
      m.position.copy(p0).add(p1).multiplyScalar(0.5);
      m.castShadow = true; booster.add(m);
    };
    for (let k = 0; k < nV; k++) {
      const a = k * 2 * Math.PI / nV, b = (k + 0.5) * 2 * Math.PI / nV, c = (k + 1) * 2 * Math.PI / nV;
      mk(a, TOP_X + 0.15, b, NOSE_X - 0.3);
      mk(b, NOSE_X - 0.3, c, TOP_X + 0.15);
    }
  }
  // chines: long fairings on the lower hull, outer face 5.85 m from the axis,
  // bevelled at the top. Tall pair either side of the raceway, short pair
  // either side of the rudder fin (CFD model: 160/200 deg to 36.8 m,
  // 59/301 deg to 28.8 m, from 4.95 m).
  {
    const standoff = 1.35, width = 0.7;
    for (const [deg, x0, x1] of [[160, 4.95, 36.8], [200, 4.95, 36.8], [59, 4.95, 28.8], [301, 4.95, 28.8]]) {
      const len = x1 - x0, bev = 2.2;
      const sh = new THREE.Shape();                  // profile in (x along body, r out from the hull)
      sh.moveTo(0, -0.1); sh.lineTo(len, -0.1); sh.lineTo(len - bev, standoff); sh.lineTo(0.25, standoff);
      sh.lineTo(0, standoff - 0.25); sh.lineTo(0, -0.1);
      const geo = new THREE.ExtrudeGeometry(sh, { depth: width, bevelEnabled: false });
      geo.translate(0, 0, -width / 2);
      geo.rotateX(Math.PI / 2);                      // shape y (radial) -> +Z, extrusion -> -Y
      geo.translate(X0 + x0, 0, R_BOOSTER);
      const m = new THREE.Mesh(geo, lightSteel);
      m.rotation.x = THREE.MathUtils.degToRad(deg);  // to its azimuth
      m.castShadow = true; m.receiveShadow = true;
      booster.add(m);
    }
  }
  // raceway (178 deg, 36 -> 68 m) and a thin conduit on the rudder side with
  // clamps every 2.5 m, from the vent band down to the engine section
  {
    const rw = new THREE.Mesh(new THREE.BoxGeometry(68 - 36, 0.3, 0.7), lightSteel);
    put(rw, X0 + 52, 178, R_BOOSTER + 0.12);
    const cd = new THREE.Mesh(new THREE.BoxGeometry(43.5 - 5.5, 0.1, 0.16), lightSteel);
    put(cd, X0 + 24.5, 0, R_BOOSTER + 0.05);
    for (let x = 6.5; x < 43; x += 2.5) put(new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.16, 0.34), darkSlot), X0 + x, 0, R_BOOSTER + 0.08);
  }
  // vent band round the common-dome station: a ring of dark slots
  {
    const slotGeo = new THREE.BoxGeometry(1.5, 0.08, 0.34);
    for (let k = 0; k < 44; k++) {
      const deg = (k + 0.5) * 360 / 44;
      if (Math.abs(((deg + 180) % 360) - 180) < 6) continue;      // gap at the conduit
      put(new THREE.Mesh(slotGeo, darkSlot), X0 + 46.4, deg, R_BOOSTER + 0.01);
    }
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER + 0.03, R_BOOSTER + 0.03, 0.18, 160, 1, true), darkSlot);
    ring.rotation.z = -Math.PI / 2; ring.position.x = X0 + 45.2; booster.add(ring);
  }
  // engine section: black band round the skirt with a row of light access
  // panels, and the thrust plate the bells hang from
  {
    const band = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER + 0.06, R_BOOSTER + 0.14, 2.4, 160, 1, true), blackMat);
    band.rotation.z = -Math.PI / 2; band.position.x = HULL0 + 1.2; band.castShadow = true; booster.add(band);
    const panel = new THREE.BoxGeometry(0.42, 0.06, 0.62);
    const panelMat = new THREE.MeshStandardMaterial({ color: 0x9a9a98, metalness: 0.6, roughness: 0.45 });
    for (let k = 0; k < 36; k++) put(new THREE.Mesh(panel, panelMat), HULL0 + 0.55, k * 10 + 5, R_BOOSTER + 0.14);
    const plate = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER + 0.1, R_BOOSTER - 0.6, 0.35, 96), blackMat);
    plate.rotation.z = -Math.PI / 2; plate.position.x = X0 + 2.6; booster.add(plate);
  }
  // grid fins (toothed V3 fins from the CFD geometry) on round bearing pods:
  // the middle ("rudder") fin on body +Z, the catch pair at +/-90 deg. At the
  // catch body +Z points away from the tower, so the pair lies across the arms.
  for (const deg of [0, 90, 270]) {             // order matches M.fins: rudder, catch 90, catch 270
    const f = gridFin();
    finMeshes.push(f);
    const piv = new THREE.Group();
    piv.userData.finPivot = true;
    piv.rotation.x = THREE.MathUtils.degToRad(deg);
    f.position.set(FIN_X, 0, R_BOOSTER);
    const pod = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.7, 0.3, 32), finMat);
    pod.rotation.x = Math.PI / 2; pod.position.set(FIN_X, 0, R_BOOSTER + 0.1);
    // actuator fairing below the fin: a dark half-cone tapering down the hull
    const fair = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.12, 2.6, 24, 1, false, -Math.PI / 2, Math.PI), finMat);
    fair.rotation.z = -Math.PI / 2;                // axis along body x: wide end at the fin, apex aft
    fair.position.set(FIN_X - 1.6, 0, R_BOOSTER - 0.05);
    piv.add(f, pod, fair); booster.add(piv);
  }
  // catch hardpoints below the fin pair
  for (const deg of [90, 270]) {
    put(new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.7, 0.5), finMat), HARDPOINT_ABOVE_COM + 0.5, deg, R_BOOSTER + 0.25);
  }
}

// engines: layout from the exporter (unit radius = outer ring), placed on the
// CFD model's rings: centre 3 at 1.1 m (exits 0.5 m below the outer ring),
// middle 10 at 2.5 m (0.2 m below), outer 20 at 4.4 m, overhanging the hull.
const engineRing = (r) => (r < 0.4 ? [1.1 / r, -0.5] : r < 0.8 ? [2.5 / r, -0.2] : [4.4 / r, 0.0]);
const engines = [];
const bellMat = new THREE.MeshStandardMaterial({ color: 0x1c1c1d, metalness: 0.55, roughness: 0.42,
                                                 side: THREE.DoubleSide, emissive: 0x000000 });
const plumeUniformsList = [];
const plumeGeo = new THREE.CylinderGeometry(1, 1, 1, 40, 32, true).translate(0, -0.5, 0);
function plumeMaterial() {
  const u = { intensity: { value: 0 }, time: { value: 0 }, alt: { value: 0 }, len: { value: 30 } };
  plumeUniformsList.push(u);
  return new THREE.ShaderMaterial({
    uniforms: u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    vertexShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_vertex>
      uniform float alt, len;
      varying float vU; varying vec3 vN; varying vec3 vV;
      void main(){
        vU = -position.y;                                   // 0 at nozzle -> 1 at tail
        float vac = smoothstep(15000., 60000., alt);
        float r = mix(0.55 + 1.3*pow(vU,0.8), 0.6 + 22.0*pow(vU,0.5), vac);
        vec3 p = vec3(position.x*r, position.y*len, position.z*r);
        vec4 w = modelMatrix*vec4(p,1.);
        vN = normalize(mat3(modelMatrix)*vec3(position.x,0.,position.z));
        vV = normalize(cameraPosition - w.xyz);
        gl_Position = projectionMatrix*viewMatrix*w;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_fragment>
      uniform float intensity, time, alt;
      varying float vU; varying vec3 vN; varying vec3 vV;
      ${NOISE}
      void main(){
        #include <logdepthbuf_fragment>
        float vac = smoothstep(15000., 60000., alt);
        float edge = pow(clamp(1. - abs(dot(vN, vV)), 0., 1.), 1.6);   // silhouette rim
        float body = pow(clamp(abs(dot(vN, vV)), 0., 1.), 0.8);         // through-thickness
        float fall = pow(1. - vU, mix(1.8, 1.2, vac));
        float core = exp(-vU * mix(9., 4., vac));
        float diamonds = (0.55 + 0.45*cos(vU*40. - time*2.)) * exp(-vU*4.) * (1. - vac);
        float flick = 0.85 + 0.15*vnoise(vec2(vU*9. - time*13., time*3.));
        vec3 hot = vec3(1.0, 0.95, 0.86);
        vec3 warm = mix(vec3(1.0, 0.52, 0.18), vec3(0.45, 0.55, 1.0), vac*0.8);
        vec3 col = mix(warm, hot, clamp(core + diamonds*0.6, 0., 1.));
        float a = (body*0.9 + edge*0.2) * fall * flick * intensity * mix(1., 0.022, vac);
        a += core * intensity * vac * 0.45;                          // bright nozzle core stays
        gl_FragColor = vec4(col * a * mix(2.2, 1.1, vac), a);
      }`
  });
}
{
  const bell = bellGeometry();
  const headMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2b, metalness: 0.6, roughness: 0.5 });
  for (let k = 0; k < 33; k++) {
    const [u, v] = M.engines.pos[k];
    const [sc, dx] = engineRing(Math.hypot(u, v));
    const g = new THREE.Group();
    const xTop = X0 + dx + BELL_LEN;                // group origin at the top of the bell
    g.position.set(xTop, u * sc, v * sc);
    const b = new THREE.Mesh(bell, bellMat.clone());
    b.rotation.z = -Math.PI / 2;                    // lathe -Y -> body -X (aft)
    b.castShadow = true;
    g.add(b);
    // powerhead up to the thrust plate
    const hLen = X0 + 2.6 - xTop;
    const head = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.4, hLen, 16), headMat);
    head.rotation.z = -Math.PI / 2; head.position.x = hLen / 2;
    g.add(head);
    const pl = new THREE.Mesh(plumeGeo, plumeMaterial());
    pl.rotation.z = -Math.PI / 2;                   // plume -Y -> body -X (aft)
    pl.position.x = -BELL_LEN + 0.1;
    pl.frustumCulled = false;
    pl.visible = false;
    g.add(pl);
    booster.add(g);
    engines.push({ group: g, bell: b, plume: pl, u: plumeUniformsList[plumeUniformsList.length - 1] });
  }
}
const engineLight = new THREE.PointLight(0xffa860, 0, 0, 2);
engineLight.position.set(X0 - 12, 0, 0);
booster.add(engineLight);

// ---------------------------------------------------------------------------
// tower, chopsticks, launch mount, tank farm

const towerMat = new THREE.MeshStandardMaterial({ color: 0xaeb1b4, metalness: 0.55, roughness: 0.5 });
const darkMat = new THREE.MeshStandardMaterial({ color: 0x3a3b3e, metalness: 0.6, roughness: 0.55 });
const concreteMat = new THREE.MeshStandardMaterial({ color: 0xa4a19b, metalness: 0.0, roughness: 0.92 });
const steelDark = new THREE.MeshStandardMaterial({ color: 0x2f3134, metalness: 0.65, roughness: 0.5 });
const TW = 12.0, TH = 146.0;
const towerRig = new THREE.Group();
towerRig.position.set(TARGET.x, 0, TARGET.z);
towerRig.rotation.y = TOWER_ROT;
scene.add(towerRig);
const _up = new THREE.Vector3(0, 1, 0);
const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
function strut(parent, a, b, t, mat, h = t) {
  const d = b.clone().sub(a), len = d.length();
  const m = new THREE.Mesh(new THREE.BoxGeometry(t, len, h), mat);
  m.quaternion.setFromUnitVectors(_up, d.normalize());
  m.position.copy(a).add(b).multiplyScalar(0.5);
  m.castShadow = true; m.receiveShadow = true;
  parent.add(m);
  return m;
}
// Instanced members (box beams between two points) for the big lattice.
function instancedBeams(members, mat) {
  const inst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mat, members.length);
  const m4 = new THREE.Matrix4(), qn = new THREE.Quaternion();
  members.forEach(([a, b, t], k) => {
    const d = b.clone().sub(a), len = d.length();
    qn.setFromUnitVectors(_up, d.clone().normalize());
    m4.compose(a.clone().add(b).multiplyScalar(0.5), qn, new THREE.Vector3(t, len, t));
    inst.setMatrixAt(k, m4);
  });
  inst.castShadow = true; inst.receiveShadow = true;
  return inst;
}
function panelTexture() {                          // cladding: steel plates with seams
  const c = document.createElement('canvas'); c.width = 512; c.height = 1024;
  const g = c.getContext('2d');
  g.fillStyle = '#a6a9ab'; g.fillRect(0, 0, 512, 1024);
  for (let k = 0; k < 2000; k++) {
    g.fillStyle = `rgba(${Math.random() < 0.5 ? '255,255,255' : '40,36,32'},${0.02 + 0.03 * Math.random()})`;
    g.fillRect(Math.random() * 512, Math.random() * 1024, 2 + 30 * Math.random(), 1 + 3 * Math.random());
  }
  g.fillStyle = 'rgba(50,50,52,0.55)';
  for (let y = 0; y <= 1024; y += 128) g.fillRect(0, y, 512, 3);
  for (let x = 0; x <= 512; x += 170) g.fillRect(x, 0, 3, 1024);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
// Tower (built facing +X in the rig; see TOWER_ROT): a truncated concrete
// pyramid base, a square lattice of heavy corner columns with an X-braced
// face per bay and plan bracing inside, steel cladding over the lower
// section, and an open frame box on top housing the drawworks.
const BASE_H = 18.0, CLAD_TOP = 58.0, TOP_FRAME = 11.0;
{
  const hs = TW / 2;
  const corners = [[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]];
  const heavy = [], light = [];
  for (const [x, z] of corners) heavy.push([V3(x, 0, z), V3(x, TH, z), 1.7]);
  const bays = 18;
  for (let i = 0; i <= bays; i++) {
    const y = TH * i / bays;
    for (let c = 0; c < 4; c++) {
      const [x0, z0] = corners[c], [x1, z1] = corners[(c + 1) % 4];
      heavy.push([V3(x0, y, z0), V3(x1, y, z1), 0.9]);                 // ring girder
      if (i < bays && y >= CLAD_TOP - 1) {                              // open faces: X bracing
        const y1 = TH * (i + 1) / bays;
        light.push([V3(x0, y, z0), V3(x1, y1, z1), 0.55]);
        light.push([V3(x1, y, z1), V3(x0, y1, z0), 0.55]);
      }
    }
    // plan bracing inside (visible through the open faces)
    light.push([V3(-hs, y, -hs), V3(hs, y, hs), 0.4]);
    light.push([V3(hs, y, -hs), V3(-hs, y, hs), 0.4]);
    // inner K-bracing panels on two faces, as on the real lattice
    if (i < bays && y >= CLAD_TOP - 1) {
      const y1 = TH * (i + 1) / bays, ym = 0.5 * (y + y1);
      for (const zz of [-hs + 0.9, hs - 0.9]) {
        light.push([V3(-hs, ym, zz), V3(0, y, zz), 0.32]);
        light.push([V3(-hs, ym, zz), V3(0, y1, zz), 0.32]);
      }
    }
  }
  heavy.push([V3(0, TH + TOP_FRAME, 0), V3(0, TH + TOP_FRAME + 12, 0), 0.4]);   // mast
  towerRig.add(instancedBeams(heavy.map(([a, b, t]) => [a.add(V3(TOWER_X, 0, 0)), b.add(V3(TOWER_X, 0, 0)), t]), towerMat));
  towerRig.add(instancedBeams(light.map(([a, b, t]) => [a.add(V3(TOWER_X, 0, 0)), b.add(V3(TOWER_X, 0, 0)), t]), towerMat));
  // cladding over the lower section (four faces, just inside the columns)
  const tex = panelTexture();
  const cladMat = new THREE.MeshStandardMaterial({ map: tex, metalness: 0.45, roughness: 0.6 });
  tex.repeat.set(2, (CLAD_TOP - BASE_H) / 16);
  for (let f = 0; f < 4; f++) {
    const pl = new THREE.Mesh(new THREE.PlaneGeometry(TW - 0.4, CLAD_TOP - BASE_H), cladMat);
    const a = f * Math.PI / 2;
    pl.position.set(TOWER_X + Math.cos(a) * (hs - 0.15), (BASE_H + CLAD_TOP) / 2, -Math.sin(a) * (hs - 0.15));
    pl.rotation.y = a + Math.PI / 2;
    pl.castShadow = true; pl.receiveShadow = true;
    towerRig.add(pl);
  }
  // truncated pyramid base (square frustum), with a darker plinth band
  const pyr = new THREE.Mesh(new THREE.CylinderGeometry(9.5 * Math.SQRT2, 18 * Math.SQRT2, BASE_H, 4, 1), concreteMat);
  pyr.rotation.y = Math.PI / 4; pyr.position.set(TOWER_X, BASE_H / 2, 0);
  pyr.castShadow = true; pyr.receiveShadow = true; towerRig.add(pyr);
  const plinth = new THREE.Mesh(new THREE.BoxGeometry(TW + 4, 3, TW + 4), darkMat);
  plinth.position.set(TOWER_X, BASE_H + 1.5, 0); plinth.castShadow = true; towerRig.add(plinth);
  // open frame box on top, wider than the tower, with the drawworks inside
  const top = new THREE.Group();
  const th = hs + 1.6, y0 = TH, y1 = TH + TOP_FRAME;
  const tc = [[-th, -th], [th, -th], [th, th], [-th, th]];
  const frame = [];
  for (const [x, z] of tc) frame.push([V3(x, y0, z), V3(x, y1, z), 0.8]);
  for (const yy of [y0, y0 + TOP_FRAME / 2, y1]) for (let c = 0; c < 4; c++) {
    const [x0, z0] = tc[c], [x1, z1] = tc[(c + 1) % 4];
    frame.push([V3(x0, yy, z0), V3(x1, yy, z1), 0.6]);
    if (yy < y1) frame.push([V3(x0, yy, z0), V3(x1, yy + TOP_FRAME / 2, z1), 0.35]);
  }
  top.add(instancedBeams(frame.map(([a, b, t]) => [a.add(V3(TOWER_X, 0, 0)), b.add(V3(TOWER_X, 0, 0)), t]), towerMat));
  const deck = new THREE.Mesh(new THREE.BoxGeometry(2 * th, 0.8, 2 * th), darkMat);
  deck.position.set(TOWER_X, y0, 0); top.add(deck);
  const house = new THREE.Mesh(new THREE.BoxGeometry(TW - 3, 5.5, TW - 2), darkMat);
  house.position.set(TOWER_X - 0.5, y0 + 3.2, 0); top.add(house);
  for (const zc of [-2.15, 2.15]) {
    const sheave = new THREE.Mesh(new THREE.CylinderGeometry(1.9, 1.9, 0.6, 32), steelDark);
    sheave.rotation.x = Math.PI / 2; sheave.position.set(TOWER_X + hs - 1.5, y0 + 2.2, zc); top.add(sheave);
  }
  top.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  towerRig.add(top);
  // propellant and gas lines up the back face, with clamp bands
  const pipeMat = new THREE.MeshStandardMaterial({ color: 0xc9ccce, metalness: 0.75, roughness: 0.3 });
  const pipes = new THREE.Group();
  for (const [dz, r] of [[-2.4, 0.55], [-1.1, 0.45], [0.1, 0.45], [1.2, 0.3], [2.1, 0.3]]) {
    const pp = new THREE.Mesh(new THREE.CylinderGeometry(r, r, TH - 8, 14), pipeMat);
    pp.position.set(TOWER_X - hs - 0.9, (TH - 8) / 2 + 4, dz); pipes.add(pp);
  }
  for (let y = 12; y < TH - 6; y += 8) {
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.4, 6.0), darkMat);
    band.position.set(TOWER_X - hs - 0.9, y, -0.2); pipes.add(band);
  }
  pipes.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  towerRig.add(pipes);
  // aircraft warning beacon on the mast
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.45, 16, 8),
    new THREE.MeshStandardMaterial({ color: 0xff2a1a, emissive: 0xff2a1a, emissiveIntensity: 2.5 }));
  beacon.position.set(TOWER_X, TH + TOP_FRAME + 12.3, 0); towerRig.add(beacon);
}

// chopsticks: a framed carriage wrapped round three faces of the tower,
// hoisted by cables from the drawworks, and two deep box-truss arms hinged at
// the face corners: level top chord carrying the catch rail and the
// shock-absorbing carts, the bottom chord rising from a deep root to a
// shallow tip that ends in a downturned hook.
const FACE_X = TOWER_X + TW / 2;
const carriage = new THREE.Group();
{
  const ch = 14.0, wrap = TW / 2 + 1.4;
  const front = new THREE.Mesh(new THREE.BoxGeometry(1.4, ch, TW + 3.0), darkMat);
  front.position.set(FACE_X + 1.0, -ch / 2 + 2.5, 0); carriage.add(front);
  for (const sd of [1, -1]) {
    const side = new THREE.Mesh(new THREE.BoxGeometry(TW + 1.0, ch * 0.7, 1.0), darkMat);
    side.position.set(TOWER_X + 0.5, -ch / 2 + 2.5, sd * wrap); carriage.add(side);
    for (const yy of [-ch + 4, 1.0]) {
      const roller = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, 1.4, 16), steelDark);
      roller.rotation.x = Math.PI / 2; roller.position.set(FACE_X - 0.4, yy, sd * (TW / 2 + 0.2));
      carriage.add(roller);
    }
  }
  for (const sd of [1, -1]) {                           // brackets under the arm roots
    strut(carriage, V3(FACE_X + 1.6, -ch + 3.5, sd * 4.2), V3(FACE_X + 2.5 + 0.2, -8.2, sd * 5.9), 0.8, towerMat);
    strut(carriage, V3(FACE_X + 1.6, -ch + 3.5, sd * 4.2), V3(FACE_X + 1.6, 1.5, sd * 4.2), 0.7, towerMat);
  }
  carriage.children.forEach((c) => { c.castShadow = true; c.receiveShadow = true; });
  carriage.position.set(0, ARM_Y, 0);
  towerRig.add(carriage);
  const cableMat = new THREE.MeshStandardMaterial({ color: 0x1a1a1a, metalness: 0.4, roughness: 0.6 });
  for (const zc of [-3.2, -1.1, 1.1, 3.2]) {
    strut(towerRig, V3(FACE_X - 1.5, ARM_Y + 2.5, zc), V3(FACE_X - 1.5, TH + 2.2, zc), 0.12, cableMat);
  }
}
const arms = [];
for (const side of [+1, -1]) {
  const hinge = new THREE.Group();
  hinge.position.set(FACE_X + 2.5, ARM_Y, side * 5.9);
  const armLen = 33.0, hw = 0.95, dRoot = 9.0, dTip = 2.4;
  const arm = new THREE.Group();
  const topY = 0.0;
  const botY = (x) => -(dRoot + (dTip - dRoot) * x / armLen);
  const P = (x, top, sz) => V3(x, top ? topY : botY(x), sz * hw);
  const bays = 9;
  for (const sz of [1, -1]) {
    strut(arm, P(0, true, sz), P(armLen, true, sz), 0.6, towerMat);    // top chord
    strut(arm, P(0, false, sz), P(armLen, false, sz), 0.55, towerMat); // bottom chord
    for (let k = 0; k <= bays; k++) {
      const x0 = armLen * k / bays;
      strut(arm, P(x0, true, sz), P(x0, false, sz), 0.4, towerMat);     // verticals
      if (k < bays) {
        const x1 = armLen * (k + 1) / bays;
        strut(arm, k % 2 ? P(x0, true, sz) : P(x0, false, sz), k % 2 ? P(x1, false, sz) : P(x1, true, sz), 0.32, towerMat);
      }
    }
  }
  for (let k = 0; k <= bays; k++) {                                      // cross ties
    const x0 = armLen * k / bays;
    strut(arm, P(x0, true, 1), P(x0, true, -1), 0.3, towerMat);
    strut(arm, P(x0, false, 1), P(x0, false, -1), 0.3, towerMat);
  }
  // downturned hook at the tip
  strut(arm, P(armLen, true, 0), V3(armLen + 1.2, -dTip - 1.8, 0), 0.9, towerMat, 2 * hw);
  // catch rail along the inner top edge and the shock-absorbing cart
  const rail = new THREE.Mesh(new THREE.BoxGeometry(armLen * 0.55, 0.5, 0.7), darkMat);
  rail.position.set(armLen * 0.62, 0.55, -side * 0.45); arm.add(rail);
  const cart = new THREE.Group();
  const cartBody = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.1, 1.5), new THREE.MeshStandardMaterial({ color: 0xc8a228, metalness: 0.3, roughness: 0.55 }));
  cartBody.position.y = 0.55; cart.add(cartBody);
  const pad = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.25, 1.3), new THREE.MeshStandardMaterial({ color: 0x151515, roughness: 0.9 }));
  pad.position.y = 1.2; cart.add(pad);
  cart.position.set(armLen * 0.62, 0.8, -side * 0.45);
  arm.add(cart);
  // bumper on the inner face that the hull settles against
  const bumper = new THREE.Mesh(new THREE.BoxGeometry(armLen * 0.4, 1.2, 0.5), new THREE.MeshStandardMaterial({ color: 0x202020, roughness: 0.95 }));
  bumper.position.set(armLen * 0.6, -1.2, -side * (hw + 0.25)); arm.add(bumper);
  const knuckle = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, dRoot + 1.5, 24), steelDark);
  knuckle.position.y = -dRoot / 2 + 0.3; knuckle.castShadow = true; hinge.add(knuckle);
  arm.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  hinge.add(arm);
  towerRig.add(hinge);
  arms.push({ hinge, side });
}

// orbital launch mount under the catch point
{
  const olm = new THREE.Group();
  const legH = 20;
  for (let k = 0; k < 6; k++) {
    const a = k * Math.PI / 3;
    const leg = new THREE.Mesh(new THREE.BoxGeometry(2.6, legH, 2.6), concreteMat);
    leg.position.set(Math.cos(a) * 10, legH / 2, Math.sin(a) * 10); leg.castShadow = true; olm.add(leg);
  }
  const table = new THREE.Mesh(new THREE.CylinderGeometry(12.5, 12.5, 3.2, 64, 1, false), darkMat);
  table.position.y = legH + 1.6; table.castShadow = true; table.receiveShadow = true; olm.add(table);
  const hole = new THREE.Mesh(new THREE.CylinderGeometry(5.2, 5.2, 3.4, 48), new THREE.MeshBasicMaterial({ color: 0x050505 }));
  hole.position.y = legH + 1.6; olm.add(hole);
  const deflector = new THREE.Mesh(new THREE.CylinderGeometry(14, 16, 1.2, 64), concreteMat);
  deflector.position.y = 0.6; deflector.receiveShadow = true; olm.add(deflector);
  olm.position.set(TARGET.x, 0, TARGET.z);
  scene.add(olm);
}
// tank farm and a few buildings for scale
{
  const tankMat = new THREE.MeshStandardMaterial({ color: 0xd9dbdc, metalness: 0.6, roughness: 0.35 });
  const farm = new THREE.Group();
  // two rows of tall vertical tanks with domed heads
  for (let k = 0; k < 10; k++) {
    const h = 28 + 4 * (k % 2), r = 4.2;
    const t = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 40), tankMat);
    const x = -(k % 5) * 12, z = Math.floor(k / 5) * 13;
    t.position.set(x, h / 2, z); farm.add(t);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(r, 32, 12, 0, 2 * Math.PI, 0, Math.PI / 2), tankMat);
    dome.scale.y = 0.45; dome.position.set(x, h, z); farm.add(dome);
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(r + 0.6, r + 0.6, 0.4, 32, 1, true), darkMat);
    ring.position.set(x, h - 1, z); farm.add(ring);                   // walkway ring
  }
  // horizontal bullet tanks on saddles
  for (let k = 0; k < 4; k++) {
    const t = new THREE.Mesh(new THREE.CapsuleGeometry(3.0, 22, 8, 32), tankMat);
    t.rotation.z = Math.PI / 2; t.position.set(-24, 5.2, 34 + k * 8); farm.add(t);
    for (const dx of [-8, 8]) {
      const sad = new THREE.Mesh(new THREE.BoxGeometry(1.2, 3, 5), concreteMat);
      sad.position.set(-24 + dx, 1.5, 34 + k * 8); farm.add(sad);
    }
  }
  // pipe rack from the farm toward the pad
  for (let k = 0; k < 3; k++) {
    const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 120, 12), tankMat);
    pipe.rotation.z = Math.PI / 2; pipe.position.set(66, 7 + k * 1.1, -14 + k * 1.2); farm.add(pipe);
  }
  for (let x = 10; x < 126; x += 12) {
    const bent = new THREE.Mesh(new THREE.BoxGeometry(0.5, 9, 4), darkMat);
    bent.position.set(x, 4.5, -12.8); farm.add(bent);
  }
  farm.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  farm.position.set(TARGET.x - 180, 0, TARGET.z - 70);
  scene.add(farm);
  const bMat = new THREE.MeshStandardMaterial({ color: 0x8c8a86, roughness: 0.85 });
  for (const [x, z, w, h, d] of [[-420, 90, 60, 14, 35], [-520, -40, 40, 22, 40], [-610, 150, 90, 10, 30]]) {
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), bMat);
    b.position.set(x, h / 2, z); b.castShadow = true; scene.add(b);
  }
}

// ---------------------------------------------------------------------------
// trajectory trail

const trailGeo = new THREE.BufferGeometry();
{
  const step = 3, pts = [];
  for (let i = 0; i < N; i += step) pts.push(M.p[3 * i], M.p[3 * i + 1], M.p[3 * i + 2]);
  trailGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  trailGeo.userData.step = step;
}
const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true,
                                                                     opacity: 0.35, depthWrite: false }));
trail.frustumCulled = false;
scene.add(trail);

// ---------------------------------------------------------------------------
// post-processing

const composer = new EffectComposer(renderer);
composer.setSize(W, H);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(W, H), 0.55, 0.55, 0.88);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// ---------------------------------------------------------------------------
// attitude sphere widget

const attCanvas = document.getElementById('attcv');
const attSize = Math.round((RENDER ? 1920 : window.innerWidth) * 0.094);
const attR = new THREE.WebGLRenderer({ canvas: attCanvas, antialias: true, alpha: true });
attR.setPixelRatio(1); attR.setSize(attSize, attSize);
const attScene = new THREE.Scene();
const attCam = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
attCam.position.set(3.2, 1.7, 3.2); attCam.lookAt(0, 0, 0);
{
  const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.28 });
  const ringMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 });
  const circle = (r, n = 96) => { const p = []; for (let k = 0; k <= n; k++) { const a = k / n * 2 * Math.PI; p.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r)); } return new THREE.BufferGeometry().setFromPoints(p); };
  for (let k = 0; k < 6; k++) { const l = new THREE.Line(circle(1), lineMat); l.rotation.x = Math.PI / 2; l.rotation.y = k * Math.PI / 6; attScene.add(l); }
  for (const y of [-0.5, 0.5]) { const l = new THREE.Line(circle(Math.sqrt(1 - y * y)), lineMat); l.position.y = y; attScene.add(l); }
  attScene.add(new THREE.Line(circle(1), ringMat));
  const nc = document.createElement('canvas'); nc.width = nc.height = 64;
  const g = nc.getContext('2d'); g.fillStyle = '#fff'; g.font = 'bold 44px DejaVu Sans, sans-serif';
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('N', 32, 34);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(nc), transparent: true }));
  sp.scale.set(0.3, 0.3, 1); sp.position.set(0, 0.18, -1.15); attScene.add(sp);        // north = -Z
  attScene.add(new THREE.AmbientLight(0xffffff, 1.2));
  const dl = new THREE.DirectionalLight(0xffffff, 2.0); dl.position.set(2, 3, 2); attScene.add(dl);
}
const miniBooster = new THREE.Group();
{
  const s = 1.7 / L_BOOSTER;
  const body = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER * s * 1.6, R_BOOSTER * s * 1.6, 1.7, 24),
    new THREE.MeshStandardMaterial({ color: 0xe8e8e8, metalness: 0.3, roughness: 0.4 }));
  body.rotation.z = -Math.PI / 2; body.position.x = (0.5 - COM_FRAC) * 1.7;
  const aft = new THREE.Mesh(new THREE.CylinderGeometry(R_BOOSTER * s * 1.62, R_BOOSTER * s * 1.62, 0.12, 24),
    new THREE.MeshStandardMaterial({ color: 0x333333 }));
  aft.rotation.z = -Math.PI / 2; aft.position.x = -COM_FRAC * 1.7 + 0.06;
  miniBooster.add(body, aft);
  for (const a of [0, Math.PI / 2, -Math.PI / 2]) {
    const f = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.22, 0.2), new THREE.MeshStandardMaterial({ color: 0x777777 }));
    const piv = new THREE.Group(); piv.rotation.x = -a;
    f.position.set((1 - COM_FRAC) * 1.7 - 0.12, 0, 0.22); piv.add(f); miniBooster.add(piv);
  }
}
attScene.add(miniBooster);

// ---------------------------------------------------------------------------
// HUD

const $ = (id) => document.getElementById(id);
const PHASE_NAMES = ['FLIP', 'BOOSTBACK BURN', 'COAST', 'LANDING BURN', 'FINAL APPROACH'];
const svgNS = 'http://www.w3.org/2000/svg';
// timeline positions follow VIDEO time, so the fast-forwarded coast does not
// crush the boostback events into one corner
function videoFrac(t) {
  const ft = M.frames.t, nPlay = ft.length - Math.round(6 * M.frames.fps);
  let lo = 0, hi = nPlay - 1;
  if (t >= ft[hi]) return 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ft[mid] <= t) lo = mid; else hi = mid; }
  return lo / (nPlay - 1);
}
const engDots = [];
{
  const svg = $('engsvg');
  // throttle gauge: 270 deg arc open at the bottom, filling clockwise
  const R_ARC = 1.28, A0 = 135, SWEEP = 270;
  const pt = (deg) => [R_ARC * Math.cos(deg * Math.PI / 180), R_ARC * Math.sin(deg * Math.PI / 180)];
  const arc = (frac) => {
    const [x0, y0] = pt(A0), [x1, y1] = pt(A0 + SWEEP * frac);
    return `M ${x0} ${y0} A ${R_ARC} ${R_ARC} 0 ${SWEEP * frac > 180 ? 1 : 0} 1 ${x1} ${y1}`;
  };
  const arcBg = document.createElementNS(svgNS, 'path');
  const arcFg = document.createElementNS(svgNS, 'path');
  for (const [p, w, o] of [[arcBg, 0.045, 0.25], [arcFg, 0.075, 1.0]]) {
    p.setAttribute('fill', 'none'); p.setAttribute('stroke', '#f4f4f2');
    p.setAttribute('stroke-width', w); p.setAttribute('stroke-opacity', o); svg.appendChild(p);
  }
  arcBg.setAttribute('d', arc(1));
  svg.userData = { arcFg, arc };
  const ring = document.createElementNS(svgNS, 'circle');
  ring.setAttribute('r', 1.12); ring.setAttribute('fill', 'none');
  ring.setAttribute('stroke', '#f4f4f2'); ring.setAttribute('stroke-opacity', 0.35); ring.setAttribute('stroke-width', 0.02);
  svg.appendChild(ring);
  for (const [u, v] of M.engines.pos) {
    const c = document.createElementNS(svgNS, 'circle');
    c.setAttribute('cx', u); c.setAttribute('cy', -v); c.setAttribute('r', 0.1);
    svg.appendChild(c); engDots.push(c);
  }
}
{
  const tl = $('timeline'), t1 = M.t[N - 1];
  M.events = M.events.filter((e) => e.name !== 'STAGE SEP');
  M.events.forEach((e) => { if (e.name === 'BOOSTBACK STARTUP') e.name = 'BOOSTBACK'; });
  // engine-count changes are dots only; the major events carry labels
  // labels in up to three rows, each label in the first row where it clears the last one
  const rowEnd = [-1, -1, -1];
  M.events.forEach((e) => {
    const minor = e.name.includes('→');
    const d = document.createElement('div');
    let cls = '';
    if (!minor) {
      const x = 100 * videoFrac(e.t), w = 1.1 * e.name.length + 2;      // label width ~ % of the bar
      let r = rowEnd.findIndex((end) => x - w / 2 > end);
      if (r < 0) r = rowEnd.indexOf(Math.min(...rowEnd));
      rowEnd[r] = x + w / 2;
      cls = ['', ' alt', ' r2'][r];
    }
    d.className = 'ev' + cls;
    d.style.left = (100 * videoFrac(e.t)) + '%';
    d.innerHTML = `<div class="dot"></div>${minor ? '' : `<div class="lab">${e.name}</div>`}`;
    tl.appendChild(d); e.el = d;
  });
}
{
  const r = M.report;
  if (r) {
    const names = { lateral_error_m: ['LATERAL ERROR', 'm'], horizontal_speed_ms: ['HORIZONTAL SPEED', 'm/s'],
      vertical_speed_ms: ['VERTICAL SPEED', 'm/s'], tilt_deg: ['TILT', '°'], body_rate_deg_s: ['BODY RATE', '°/s'] };
    let html = `<div class="h">${r.caught ? 'CATCH CONFIRMED' : 'NO CATCH'}</div>`;
    for (const [k, [lab, u]] of Object.entries(names))
      html += `<div class="row"><span>${lab}</span><b class="mono">${r.checks[k][0].toFixed(2)} ${u}</b></div>`;
    html += `<div class="row"><span>PROPELLANT LEFT</span><b class="mono">${r.prop_t.toFixed(1)} t</b></div>`;
    $('score').innerHTML = html;
    if (!r.caught) $('score').style.borderLeftColor = '#d03b3b';
  }
}
const fmt = (x, d = 0) => x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
function clock(t) {
  const s = Math.max(0, Math.floor(t)); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, ss = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}
// grid fin gauge: one bar per fin, filling up or down from the centre with its
// deflection (full scale = the 20 deg limit)
const finBars = (() => {
  const svg = document.getElementById('finsvg');
  if (!svg) return null;
  const NS = 'http://www.w3.org/2000/svg';
  const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
  const bars = [];
  ['R', '90', '270'].forEach((lab, c) => {
    const x = 10 + c * 24;
    mk('rect', { x: x, y: 6, width: 10, height: 56, fill: 'rgba(244,244,242,0.10)', stroke: 'rgba(244,244,242,0.35)', 'stroke-width': 0.6 });
    mk('line', { x1: x - 2, y1: 34, x2: x + 12, y2: 34, stroke: 'rgba(244,244,242,0.6)', 'stroke-width': 0.8 });
    bars.push(mk('rect', { x: x + 1, y: 34, width: 8, height: 0, fill: '#ffffff' }));
    const t = mk('text', { x: x + 5, y: 73, 'text-anchor': 'middle', 'font-size': 8.5, fill: 'rgba(244,244,242,0.8)', 'font-family': 'monospace' });
    t.textContent = lab;
  });
  const cap = mk('text', { x: 38, y: 85, 'text-anchor': 'middle', 'font-size': 7.4, fill: 'rgba(244,244,242,0.65)', 'letter-spacing': 1.6 });
  cap.textContent = 'GRID FINS';
  return bars;
})();
function updateFins(fins) {
  if (!finBars) return;
  finBars.forEach((b, c) => {
    const u = Math.max(-1, Math.min(1, (fins[c] || 0) / 20));
    const hgt = Math.abs(u) * 27;
    b.setAttribute('y', u >= 0 ? 34 - hgt : 34);
    b.setAttribute('height', hgt);
    b.setAttribute('fill', Math.abs(u) > 0.95 ? '#ffb020' : '#ffffff');
  });
}

// event callouts: a banner for each major moment, shown for ~3 s of video
const CALLOUTS = (() => {
  const out = [];
  const nice = { 'BOOSTBACK': ['BOOSTBACK BURN', 'turning back toward the tower'],
                 'BOOSTBACK SHUTDOWN': ['BOOSTBACK SHUTDOWN', 'coasting back'],
                 'APOGEE': ['APOGEE', 'top of the arc'],
                 'LANDING BURN': ['LANDING BURN', 'thirteen engines'], 'CATCH': ['CATCH', 'the chopsticks have it'] };
  M.events.forEach((e) => { if (nice[e.name]) out.push({ t: e.t, txt: nice[e.name][0], sub: nice[e.name][1] }); });
  // max dynamic pressure on the way down, and the drop through Mach 1
  let qmax = 0, tq = 0, tSub = null, prevM = 0;
  for (let i = 0; i < N; i++) {
    const h = M.p[3 * i + 1], v = Math.hypot(M.v[3 * i], M.v[3 * i + 1], M.v[3 * i + 2]);
    const atm = atmos(h), q = 0.5 * atm.rho * v * v, m = v / atm.a;
    if (q > qmax) { qmax = q; tq = M.t[i]; }
    if (i > 0 && prevM >= 1 && m < 1 && tSub === null && M.t[i] > 30) tSub = M.t[i];
    prevM = m;
  }
  if (qmax > 1000) out.push({ t: tq, txt: 'MAX-Q', sub: `${(qmax / 1000).toFixed(0)} kPa on the way down` });
  if (tSub !== null) out.push({ t: tSub, txt: 'SUBSONIC', sub: 'through Mach 1' });
  // video frame of each
  const ft = M.frames.t;
  out.forEach((c) => { let k = 0; while (k < ft.length - 1 && ft[k] < c.t) k++; c.k = k; });
  return out.sort((a, b) => a.k - b.k);
})();
let CUR_FRAME = 0;
function showCallout(txt, sub, age) {
  const a = age < 0 ? 0 : age < 0.35 ? age / 0.35 : age < 2.6 ? 1 : Math.max(0, 1 - (age - 2.6) / 0.5);
  $('callout').style.opacity = a.toFixed(3);
  if (a > 0) { $('cotxt').textContent = txt; $('cosub').textContent = sub; }
}
function callout(_t) {
  const fps = M.frames.fps || 30;
  let best = null;
  for (const c of CALLOUTS) { const age = (CUR_FRAME - c.k) / fps; if (age >= 0 && age < 3.1) best = { c, age }; }
  if (best) showCallout(best.c.txt, best.c.sub, best.age); else $('callout').style.opacity = 0;
}

function updateHud(st, rate, holdFrac, shot = 0) {
  updateFins(st.fins);
  const spd = st.v.length() * 3.6, alt = st.p.y / 1000;
  $('spd').innerHTML = `${fmt(spd)}<span class="u">KM/H</span>`;
  $('alt').innerHTML = alt >= 10 ? `${fmt(alt, 1)}<span class="u">KM</span>` : `${fmt(st.p.y)}<span class="u">M</span>`;
  const dx = st.p.x - TARGET.x, dz = st.p.z - TARGET.z, d = Math.hypot(dx, dz);
  $('dist').innerHTML = d >= 2000 ? `${fmt(d / 1000, 1)}<span class="u">KM</span>` : `${fmt(d, d < 20 ? 1 : 0)}<span class="u">M</span>`;
  $('prop').innerHTML = `${fmt(st.prop, 1)}<span class="u">T</span>`;
  {
    const atm = atmos(st.p.y), V = st.v.length();
    $('mach').textContent = (V / atm.a).toFixed(2);
    const qk = 0.5 * atm.rho * V * V / 1000;
    $('qbar').innerHTML = `${qk < 10 ? qk.toFixed(1) : fmt(qk)}<span class="u">KPA</span>`;
    $('vz').innerHTML = `${fmt(st.v.y)}<span class="u">M/S</span>`;
    $('thr').innerHTML = `${fmt(100 * Math.max(0, st.throttle) * (st.n > 0 ? 1 : 0))}<span class="u">%</span>`;
    $('tiltv').innerHTML = `${(st.tilt || 0).toFixed(1)}<span class="u">°</span>`;
    // progress through the current phase
    const ph = st.phase;
    let a = st.i, b = st.i;
    while (a > 0 && M.phase[a - 1] === ph) a--;
    while (b < N - 1 && M.phase[b + 1] === ph) b++;
    $('phasefill').style.width = (100 * Math.min(1, Math.max(0, (st.t - M.t[a]) / Math.max(M.t[b] - M.t[a], 1e-6)))) + '%';
  }
  callout(st.t);
  $('clk').textContent = clock(st.t);
  $('phase').textContent = holdFrac > 0 ? (M.report && M.report.caught ? 'CAUGHT' : 'MISSED') : PHASE_NAMES[st.phase];
  const lit = new Set(M.engines.lit[String(st.n)] || [...Array(st.n).keys()]);
  engDots.forEach((c, k) => { c.setAttribute('fill', lit.has(k) ? '#ffffff' : 'rgba(244,244,242,0.28)'); });
  $('engcap').textContent = `${st.n} / 33`;
  const svg = $('engsvg');
  const f = Math.max(0, Math.min(1, st.throttle));
  svg.userData.arcFg.setAttribute('d', f > 0.005 ? svg.userData.arc(f) : '');
  const t1 = M.t[N - 1];
  $('tldone').style.width = (100 * videoFrac(st.t)) + '%';
  M.events.forEach((e) => e.el.classList.toggle('past', e.t <= st.t + 1e-6));
  if (shot > 0) {
    const name = (M.frames.shots || {})[String(shot)] || 'REPLAY';
    $('warpx').textContent = 'REPLAY';
    $('warpsub').textContent = `${name} · ${rate < 0.99 ? rate.toFixed(2).replace(/0$/, '') + '× SLOW MOTION' : '1× REAL TIME'}`;
  } else if (holdFrac > 0) { $('warpx').textContent = '■'; $('warpsub').textContent = 'HOLD'; }
  else if (rate < 1.05) { $('warpx').textContent = '1×'; $('warpsub').textContent = 'REAL TIME'; }
  else { $('warpx').textContent = `${rate.toFixed(rate < 10 ? 1 : 0)}× ▸▸`; $('warpsub').textContent = 'FAST FORWARD'; }
  $('score').style.opacity = Math.min(1, holdFrac * 3).toFixed(3);
}

// ---------------------------------------------------------------------------
// camera director: broadcast-style shots, cut between, smooth within

const tCut = M.t[Math.max(0, M.phase.findIndex((p) => p === 2))];        // start of coast
const iApproach = (() => { for (let i = 0; i < N; i++) if (M.phase[i] === 2 && M.p[3 * i + 1] < 8000) return i; return N - 1; })();
const tApproach = M.t[iApproach];
const tIgn = M.ignition_t ?? M.t[N - 1] - 30;
const tEnd = M.t[N - 1];
// Catch camera: compass bearing from the catch point, 600 m out. Tower 1
// keeps its original shot (SSW, looking across the arms); for Tower 2 the
// camera stands SSE, ~30 deg off the arm axis, looking into the open mouth
// with the sun (from the SE) behind it -- the tower-relative position of the
// Tower 1 shot would look straight into the sun.
const CAM_BEARING = THREE.MathUtils.degToRad(TWR.camera_bearing ??
  (Math.abs(TWR.facing_deg - 90) < 1 ? 205.7 : TWR.facing_deg - 30));
const bearingWorld = (b, d, y) => new THREE.Vector3(TARGET.x + d * Math.sin(b), y, TARGET.z - d * Math.cos(b));
// Raised to ~tower-top height (was 18 m) so the landing is seen side-on
// rather than from below: the lean and the turn-in at the end of the burn
// read against the horizon.
const GROUND_CAM = bearingWorld(CAM_BEARING, 700, 120);
const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
const _v = new THREE.Vector3();

const frameAt = (t) => { const ft = M.frames.t; let k = 0; while (k < ft.length - 1 && ft[k] < t) k++; return k; };
const VT_CUT = frameAt(tCut) / M.frames.fps, VT_APP = frameAt(tApproach) / M.frames.fps;
const CAM_KEYS = [
  { vt: 0.0,           d: 260, az: 0.90, el: 0.36, lead: 0.0, fov: 38 },
  { vt: VT_CUT,        d: 210, az: 1.26, el: 0.36, lead: 0.0, fov: 38 },
  { vt: VT_CUT + 6.0,  d: 300, az: 0.30, el: 0.95, lead: 0.6, fov: 40 },
  { vt: VT_APP - 7.0,  d: 520, az: 0.15, el: 0.80, lead: 0.5, fov: 38 },
  { vt: VT_APP,        d: 380, az: 0.25, el: 0.55, lead: 0.3, fov: 36 },
];
function flyCam(vt) {
  const K = CAM_KEYS;
  if (vt <= K[0].vt) return K[0];
  for (let i = 0; i < K.length - 1; i++) {
    if (vt <= K[i + 1].vt) {
      const u = smooth(K[i].vt, K[i + 1].vt, vt), o = {};
      for (const f of ['d', 'az', 'el', 'lead', 'fov']) o[f] = K[i][f] + u * (K[i + 1][f] - K[i][f]);
      return o;
    }
  }
  return K[K.length - 1];
}

// --- landing replays (shot ids from the exporter's REPLAYS) ---------------
const P_IGN = stateAt(tIgn).p.clone();
const APPROACH_DIR = (() => {
  const d = new THREE.Vector3(TARGET.x - P_IGN.x, 0, TARGET.z - P_IGN.z);
  return d.lengthSq() > 1 ? d.normalize() : new THREE.Vector3(1, 0, 0);
})();
// side of the approach path with the sun behind the camera
const SIDE_DIR = (() => {
  const n = new THREE.Vector3(-APPROACH_DIR.z, 0, APPROACH_DIR.x);
  return n.dot(new THREE.Vector3(SUN_DIR.x, 0, SUN_DIR.z)) < 0 ? n.negate() : n;
})();
const SIDE_ANCHOR = P_IGN.clone().lerp(TARGET, 0.55).setY(0).addScaledVector(SIDE_DIR, 820);
// sea-level camera: offshore along the approach (the booster comes in from
// over the Gulf), a little to the sun side so the booster is lit
const SEA_CAM = (() => {
  const c = TARGET.clone().setY(0).addScaledVector(APPROACH_DIR, -3500).addScaledVector(SIDE_DIR, 900);
  return c.setY(3.0);
})();
// aerial camera: 230 m up, 280 m out on the sun side of the tower
const AERIAL_CAM = TARGET.clone().setY(230).addScaledVector(SIDE_DIR, 260).addScaledVector(APPROACH_DIR, -90);
const frameFov = (dist, span) => THREE.MathUtils.clamp(THREE.MathUtils.radToDeg(2 * Math.atan(span / (2 * dist))), 6, 60);
function replayCam(st, shot, shotT) {
  const p = st.p;
  const finPt = new THREE.Vector3(FIN_X, 0, 0).applyQuaternion(st.q).add(p);
  camera.up.set(0, 1, 0);
  if (shot === 1) {
    // SIDE VIEW: square to the divert, camera height following the booster
    // (lagging a little below it), so the lean, the divert and the turn back
    // to vertical are seen side-on against the horizon.
    camera.position.copy(SIDE_ANCHOR).setY(Math.max(30, 0.85 * p.y + 20));
    const look = p.clone().lerp(TARGET.clone().setY(TARGET.y + 25), smooth(tEnd - 12, tEnd - 2, st.t) * 0.5);
    camera.lookAt(look);
    camera.fov = frameFov(camera.position.distanceTo(p), L_BOOSTER * 3.2);
  } else if (shot === 2) {
    // OVERHEAD: a drone high over the pad looking down on the booster and
    // the tower: the lateral divert, the lean and the roll onto the arms.
    camera.position.copy(TARGET).setY(340).addScaledVector(SIDE_DIR, 75).addScaledVector(APPROACH_DIR, -35);
    camera.lookAt(p.clone().lerp(TARGET, 0.3));
    camera.fov = frameFov(camera.position.distanceTo(p), L_BOOSTER * 2.2 + 30);
  } else if (shot === 6) {
    // FROM THE SEA: a long lens at sea level ~3.5 km offshore, the tower in
    // the lower part of the frame and the booster flying in from above it.
    // The frame eases down onto the tower as the booster comes in.
    camera.position.copy(SEA_CAM);
    const towerMid = towerWorld(TOWER_X, 85.0, 0.0);
    const high = TARGET.clone().setY(Math.max(p.y, 250));
    const look = towerMid.clone().lerp(high, 0.42 * (1 - smooth(tEnd - 14, tEnd - 2, st.t)));
    camera.lookAt(look);
    const span = Math.max(p.y * 1.35, 900);           // stays wide: the tower small in the frame
    camera.fov = frameFov(camera.position.distanceTo(look), span);
  } else if (shot === 7) {
    // AERIAL: a drone holding 230 m up, ~280 m from the tower: it looks up at
    // the booster coming in, follows it down past its own height, and ends
    // looking down on the catch.
    camera.position.copy(AERIAL_CAM);
    camera.lookAt(p.clone().lerp(finPt, 0.5));
    camera.fov = frameFov(camera.position.distanceTo(p), L_BOOSTER * 2.8);
  } else if (shot === 5) {
    // FIN CAM: riding on the booster beside a catch fin, looking up the hull
    // at it as the fins steer the entry (body frame, so the camera moves with
    // the vehicle and the fin deflections read directly).
    const toW = (x, y, z) => new THREE.Vector3(x, y, z).applyQuaternion(st.q).add(p);
    camera.position.copy(toW(FIN_X - 16.0, R_BOOSTER + 9.0, 5.5));
    camera.up.copy(new THREE.Vector3(1, 0, 0).applyQuaternion(st.q));   // nose up in frame
    camera.lookAt(toW(FIN_X - 0.5, R_BOOSTER + 2.0, 0.0));
    camera.fov = 40;
  } else if (shot === 3) {
    // TOWER CAM: on the front of the top frame, looking out at the incoming
    // booster and down onto the arms as it settles.
    camera.position.copy(towerWorld(TOWER_X + TW / 2 + 1.0, TH + 6.0, 2.0));
    camera.lookAt(finPt.clone().lerp(p, 0.35));
    camera.fov = THREE.MathUtils.lerp(58, 42, smooth(tEnd - 8, tEnd, st.t));
  } else {
    // ARM CAM: beside the mouth, just above the arms, on the fins and the
    // catch carts as they meet.
    camera.position.copy(towerWorld(6.0, ARM_Y + 7.0, -20.0));
    camera.lookAt(finPt);
    camera.fov = 38;
  }
}

function director(st, videoT, holdT, shot = 0, shotT = 0) {
  const p = st.p;
  const nose = new THREE.Vector3(1, 0, 0).applyQuaternion(st.q);
  if (shot > 0) { replayCam(st, shot, shotT); camera.updateProjectionMatrix(); return; }
  if (st.t < tApproach) {
    // ONE CONTINUOUS SHOT from separation to the approach: a chase orbit
    // through flip and boostback, then (with no cut) the camera swings up
    // and round behind the booster to look down on it and ahead toward the
    // Earth and the tower while the coast fast-forwards. Keyframed in VIDEO
    // time, so the move looks the same whatever the time warp.
    const c = flyCam(videoT);
    const off = new THREE.Vector3(Math.cos(c.el) * Math.cos(c.az), Math.sin(c.el),
                                  Math.cos(c.el) * Math.sin(c.az)).multiplyScalar(c.d);
    camera.position.copy(p).add(off);
    camera.up.set(0, 1, 0);
    const toTower = new THREE.Vector3(TARGET.x - p.x, 0, TARGET.z - p.z);
    if (toTower.lengthSq() > 1) toTower.normalize();
    const lookDir = toTower.multiplyScalar(0.85).add(new THREE.Vector3(0, -0.55, 0)).normalize();
    camera.lookAt(_v.copy(p).addScaledVector(nose, 6 * (1 - c.lead))
                    .addScaledVector(lookDir, c.lead * c.d * 0.45));
    camera.fov = c.fov;
  } else {
    // GROUND TRACKING CAMERA with a long lens, easing to a fixed catch framing
    camera.position.copy(GROUND_CAM);
    const catchFrame = towerWorld(-10, TARGET.y - 8, 0);
    const w = smooth(tEnd - 16, tEnd - 3, st.t);
    const look = new THREE.Vector3().lerpVectors(p, catchFrame, w);
    const dist = camera.position.distanceTo(p);
    const fovTrack = THREE.MathUtils.radToDeg(2 * Math.atan((L_BOOSTER * 2.6) / (2 * dist)));
    const fovCatch = 21;
    camera.fov = THREE.MathUtils.clamp(THREE.MathUtils.lerp(fovTrack, fovCatch, w), 1.2, 45);
    if (holdT > 0) {                                       // slow push-in on the caught booster
      const k = smooth(0, 6, holdT);
      camera.position.lerp(bearingWorld(CAM_BEARING - 0.06, 520, 110), k);
      camera.fov = THREE.MathUtils.lerp(fovCatch, 16, k);
    }
    camera.up.set(0, 1, 0);
    camera.lookAt(look);
  }
  camera.updateProjectionMatrix();
}

// ---------------------------------------------------------------------------
// optional external models: viz3d/assets/models/booster.glb and tower.glb
// (see the README there). Each replaces the procedural model; the plumes,
// engine glow and the animated chopsticks stay procedural unless the model
// configuration says the file brings its own.

async function fetchJSON(u) {
  try { const r = await fetch(u); return r.ok ? await r.json() : {}; } catch (e) { return {}; }
}
const MODEL_CFG = window.MODEL_CONFIG || await fetchJSON('./assets/models/models.json');
async function loadModel(name) {
  const loader = new GLTFLoader();
  try {
    const b64 = window.MODELS_B64 && window.MODELS_B64[name];
    if (b64) {
      const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      return (await loader.parseAsync(bin.buffer, '')).scene;
    }
    const file = (MODEL_CFG[name] && MODEL_CFG[name].file) || `${name}.glb`;
    const r = await fetch(`./assets/models/${file}`);
    if (!r.ok) return null;
    return (await loader.parseAsync(await r.arrayBuffer(), './assets/models/')).scene;
  } catch (e) { console.warn(`model ${name}:`, e.message); return null; }
}
const deg = THREE.MathUtils.degToRad;
// Put the model's long axis on `axis` ('x' or 'y'), scale it to `length` m,
// and return it wrapped in a group whose bounding box is known.
function fitModel(root, cfg, axis, length) {
  const holder = new THREE.Group();
  holder.add(root);
  root.updateMatrixWorld(true);
  if (cfg.rotation) root.rotation.set(...cfg.rotation.map(deg));
  else {
    const sz = new THREE.Box3().setFromObject(root).getSize(new THREE.Vector3());
    const longest = sz.x >= sz.y && sz.x >= sz.z ? 'x' : (sz.y >= sz.z ? 'y' : 'z');
    if (axis === 'x' && longest === 'y') root.rotation.z = -Math.PI / 2;     // +Y (nose up) -> +X
    if (axis === 'x' && longest === 'z') root.rotation.y = Math.PI / 2;      // +Z -> +X
    if (axis === 'y' && longest === 'x') root.rotation.z = Math.PI / 2;
    if (axis === 'y' && longest === 'z') root.rotation.x = -Math.PI / 2;
  }
  if (cfg.flip) root.rotation.z += Math.PI;
  holder.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(holder);
  const sz = box.getSize(new THREE.Vector3());
  const k = (cfg.scale || 1) * length / (axis === 'x' ? sz.x : sz.y);
  holder.scale.setScalar(k);
  holder.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return { holder, box, k };
}
if (MODEL_CFG.booster !== false) {
  const m = await loadModel('booster');
  if (m) {
    const cfg = MODEL_CFG.booster || {};
    const { holder, box, k } = fitModel(m, cfg, 'x', cfg.length || L_BOOSTER);
    const c = box.getCenter(new THREE.Vector3());
    // aft end at AFT_X, centred on the body axis, then the fin roll
    holder.position.set(AFT_X - k * box.min.x, -k * c.y, -k * c.z);
    const roll = new THREE.Group();
    roll.rotation.x = deg(cfg.roll || 0);
    roll.add(holder);
    const keep = new Set([engineLight, ...engines.map((e) => e.group)]);
    booster.children.forEach((o) => { if (!keep.has(o)) o.visible = false; });
    if (cfg.hide_bells !== false) engines.forEach((e) => { e.bell.visible = false; });
    booster.add(roll);
    console.log('booster model loaded');
  }
}
if (MODEL_CFG.tower !== false) {
  const m = await loadModel('tower');
  if (m) {
    const cfg = MODEL_CFG.tower || {};
    const { holder, box, k } = fitModel(m, cfg, 'y', cfg.height || TH);
    const c = box.getCenter(new THREE.Vector3());
    holder.position.set(TOWER_X - k * c.x, -k * box.min.y, -k * c.z);
    const yaw = new THREE.Group();
    yaw.add(holder);
    // the model's arms must open toward tower-local +X; `yaw` turns it there
    yaw.position.set(TOWER_X, 0, 0); holder.position.x += -TOWER_X;
    yaw.rotation.y = deg(cfg.yaw || 0);
    const keep = new Set(cfg.has_arms ? [] : [carriage, ...arms.map((a) => a.hinge)]);
    towerRig.children.forEach((o) => { if (!keep.has(o)) o.visible = false; });
    towerRig.add(yaw);
    console.log('tower model loaded');
  }
}

// ---------------------------------------------------------------------------
// frame

const armOpen = THREE.MathUtils.degToRad(38);
const lastP = new THREE.Vector3();
function drawAt(simT, rate, videoT, holdT, shot = 0, shotT = 0) {
  const st = stateAt(simT);
  booster.position.copy(st.p);
  booster.quaternion.copy(st.q);
  finMeshes.forEach((f, c) => { f.rotation.z = THREE.MathUtils.degToRad(st.fins[c]); });

  // engines and plumes
  const litSet = new Set(M.engines.lit[String(st.n)] || []);
  const alt = st.p.y;
  const on = st.throttle > 0 && st.n > 0;
  engines.forEach((e, k) => {
    const lit = on && litSet.has(k);
    e.plume.visible = lit;
    const vac = THREE.MathUtils.smoothstep(alt, 15000, 60000);
    e.u.intensity.value = lit ? (0.55 + 0.45 * st.throttle) * (1 - 0.3 * vac) : 0;
    e.u.time.value = videoT;
    e.u.alt.value = alt;
    e.u.len.value = THREE.MathUtils.lerp(26 + 20 * st.throttle, 220, vac);
    e.bell.material.emissive.setRGB(lit ? 0.9 : 0, lit ? 0.35 : 0, lit ? 0.12 : 0);
    e.bell.material.emissiveIntensity = lit ? 0.6 : 0;
  });
  engineLight.intensity = on ? 900 * st.throttle * Math.sqrt(st.n) : 0;
  // the ship flying on after hot staging, and the shock / vapor cones
  placeShip(PRO_S + (simT - M.t[0]), simT - M.t[0]);
  updateAeroEffects(st, videoT);

  // chopsticks close over the last seconds of the approach
  // chopsticks close continuously through the landing burn: from ignition
  // until about a second before the booster settles between them
  const closeU = THREE.MathUtils.smoothstep(simT, tIgn, tEnd - 1.0);
  const ang = armOpen * (1 - closeU) + THREE.MathUtils.degToRad(-2.5) * closeU;
  arms.forEach(({ hinge, side }) => { hinge.rotation.y = side * -ang; });

  // trail up to now, faded out near the ground cam where it would clutter
  const s = trailGeo.userData.step;
  trailGeo.setDrawRange(0, Math.max(2, Math.floor(st.i / s) + 1));
  trail.material.opacity = shot === 1 || shot === 2 ? 0.45 : (st.t < tApproach ? 0.4 : 0.18);

  if (controls && controls.enabled) {
    camera.position.add(_v.copy(st.p).sub(lastP));          // free camera rides along
    controls.target.copy(st.p); controls.update();
  } else if (params.has('closeup')) {
    // debug: look at the top of the booster from a chosen azimuth/elevation
    const [az, el, d, bx] = params.get('closeup').split(',').map(Number);   // bx: body station to look at
    const top = new THREE.Vector3(Number.isFinite(bx) ? bx : FIN_X, 0, 0).applyQuaternion(st.q).add(st.p);
    camera.position.set(top.x + d * Math.cos(el) * Math.cos(az), top.y + d * Math.sin(el),
                        top.z + d * Math.cos(el) * Math.sin(az));
    camera.up.set(0, 1, 0); camera.lookAt(top); camera.fov = 30; camera.updateProjectionMatrix();
  } else director(st, videoT, holdT, shot, shotT);
  lastP.copy(st.p);

  // environment uniforms
  const camAlt = camera.position.y + (camera.position.x ** 2 + camera.position.z ** 2) / (2 * R_EARTH);
  skyUniforms.camAlt.value = camAlt; skyUniforms.camPos.value.copy(camera.position);
  earthUniforms.camAlt.value = camAlt; earthUniforms.camPos.value.copy(camera.position);
  sky.position.copy(camera.position);
  // shadows only matter near the pad
  sun.target.position.set(TARGET.x - 10, 60, TARGET.z);
  sun.position.copy(sun.target.position).addScaledVector(SUN_DIR, 1200);
  bloom.strength = 0.42 - 0.12 * THREE.MathUtils.smoothstep(camAlt, 20000, 80000);

  composer.render();

  miniBooster.quaternion.copy(st.q);
  attR.render(attScene, attCam);

  updateHud(st, rate, holdT > 0 ? Math.min(1, holdT / 3) : 0, shot);
}


// ---------------------------------------------------------------------------
// atmosphere (US 1976, approximate) for the Mach number and dynamic pressure
// the shock and vapor-cone effects follow

function atmos(h) {
  h = Math.max(0, h);
  let T;
  if (h < 11000) T = 288.15 - 0.0065 * h;
  else if (h < 20000) T = 216.65;
  else if (h < 32000) T = 216.65 + 0.001 * (h - 20000);
  else if (h < 47000) T = 228.65 + 0.0028 * (h - 32000);
  else if (h < 51000) T = 270.65;
  else if (h < 71000) T = 270.65 - 0.0028 * (h - 51000);
  else T = Math.max(186.9, 214.65 - 0.002 * (h - 71000));
  const rho = 1.225 * Math.exp(-h / 8400 - (h > 11000 ? (h - 11000) / 1.6e5 : 0));
  return { T, rho, a: Math.sqrt(1.4 * 287.05 * T) };
}

// ---------------------------------------------------------------------------
// shock cone: the bow shock off the leading end, opening behind it at about
// the Mach angle. A hyperbola r(s) = tan(mu) sqrt(s^2 + 2 s Rc / tan^2 mu) with
// the nose radius of curvature Rc of a blunt body's bow shock; drawn as a
// refracting sheet: bright where seen edge-on, clear face-on. Its strength
// follows the dynamic pressure (invisible in the thin air of the coast).

const shockUni = { intensity: { value: 0 }, time: { value: 0 } };
const shockMat = new THREE.ShaderMaterial({
  uniforms: shockUni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  vertexShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_vertex>
    varying vec3 vN; varying vec3 vV; varying float vS;
    void main(){
      vec4 w = modelMatrix*vec4(position,1.);
      vN = normalize(mat3(modelMatrix)*normal);
      vV = normalize(cameraPosition - w.xyz);
      vS = uv.y;
      gl_Position = projectionMatrix*viewMatrix*w;
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_fragment>
    uniform float intensity, time;
    varying vec3 vN; varying vec3 vV; varying float vS;
    void main(){
      #include <logdepthbuf_fragment>
      float rim = pow(clamp(1. - abs(dot(normalize(vN), normalize(vV))), 0., 1.), 3.0);
      float fade = smoothstep(1.0, 0.25, vS) * smoothstep(0.0, 0.03, vS);
      float a = rim * fade * intensity;
      gl_FragColor = vec4(vec3(0.82, 0.9, 1.0) * a, a);
    }`
});
const shockMesh = new THREE.Mesh(new THREE.BufferGeometry(), shockMat);
shockMesh.frustumCulled = false;
scene.add(shockMesh);
let shockKey = '';
function shockGeometry(mach, Rc, len) {
  const mu = Math.asin(1 / Math.max(mach, 1.001)), tm = Math.tan(mu);
  const pts = [];
  for (let k = 0; k <= 48; k++) {
    const s = len * Math.pow(k / 48, 1.6);
    pts.push(new THREE.Vector2(tm * Math.sqrt(s * s + 2 * s * Rc / (tm * tm)), -s));
  }
  return new THREE.LatheGeometry(pts, 72);            // axis -Y: we turn it onto -V
}

// vapor cone: condensation in the expansion round the body near Mach 1 in moist
// low air. A noisy white collar opening behind the leading end.
const vaporUni = { intensity: { value: 0 }, time: { value: 0 } };
const vaporMat = new THREE.ShaderMaterial({
  uniforms: vaporUni, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  vertexShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_vertex>
    varying vec2 vUv; varying vec3 vN; varying vec3 vV;
    void main(){
      vUv = uv;
      vec4 w = modelMatrix*vec4(position,1.);
      vN = normalize(mat3(modelMatrix)*normal);
      vV = normalize(cameraPosition - w.xyz);
      gl_Position = projectionMatrix*viewMatrix*w;
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_fragment>
    uniform float intensity, time;
    varying vec2 vUv; varying vec3 vN; varying vec3 vV;
    ${NOISE}
    void main(){
      #include <logdepthbuf_fragment>
      float n = 0.6*vnoise(vec2(vUv.x*38., vUv.y*6. - time*3.)) + 0.4*vnoise(vec2(vUv.x*90., vUv.y*14. + time*5.));
      float band = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.45, vUv.y);
      float soft = 0.45 + 0.55*pow(clamp(1. - abs(dot(normalize(vN), normalize(vV))), 0., 1.), 0.7);
      float a = clamp(band * soft * (0.35 + 0.9*n) * intensity, 0., 0.85);
      gl_FragColor = vec4(vec3(0.96, 0.97, 1.0), a);
    }`
});
const vaporMesh = (() => {
  const pts = [];
  for (let k = 0; k <= 24; k++) { const u = k / 24; pts.push(new THREE.Vector2(R_BOOSTER + 0.3 + 7.5 * Math.pow(u, 0.8), -u * 14.0)); }
  return new THREE.Mesh(new THREE.LatheGeometry(pts, 96), vaporMat);
})();
vaporMesh.frustumCulled = false;
scene.add(vaporMesh);

const _vh = new THREE.Vector3(), _nose = new THREE.Vector3(), _lead = new THREE.Vector3(), _qa = new THREE.Quaternion();
function updateAeroEffects(st, videoT) {
  const V = st.v.length(), atm = atmos(st.p.y), mach = V / atm.a, q = 0.5 * atm.rho * V * V;
  shockUni.time.value = videoT; vaporUni.time.value = videoT;
  if (V < 30) { shockMesh.visible = false; vaporMesh.visible = false; return { mach, q }; }
  _vh.copy(st.v).normalize();
  _nose.set(1, 0, 0).applyQuaternion(st.q);
  // the leading end: the one facing the oncoming air (engines first on the way down)
  const noseLeads = _nose.dot(_vh) > 0;
  _lead.copy(st.p).addScaledVector(_nose, noseLeads ? NOSE_X : AFT_X);
  // shock: stand-off ~0.25 R ahead of the leading face, along the flight direction
  const sI = 0.55 * THREE.MathUtils.smoothstep(q, 800, 25000) * THREE.MathUtils.smoothstep(mach, 1.03, 1.25);
  shockMesh.visible = sI > 0.003;
  if (shockMesh.visible) {
    const key = `${mach.toFixed(2)}`;
    if (key !== shockKey) { shockMesh.geometry.dispose(); shockMesh.geometry = shockGeometry(mach, 1.4 * R_BOOSTER, 5 * L_BOOSTER); shockKey = key; }
    shockMesh.position.copy(_lead).addScaledVector(_vh, 0.3 * R_BOOSTER);
    shockMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), _vh);   // lathe +Y -> flight direction
    shockUni.intensity.value = sI;
  }
  // vapor cone: near Mach 1, low (moist) air only
  const vI = Math.exp(-(((mach - 1.0) / 0.1) ** 2)) * (1 - THREE.MathUtils.smoothstep(st.p.y, 3500, 9000))
           * THREE.MathUtils.smoothstep(q, 5000, 20000);
  vaporMesh.visible = vI > 0.01;
  if (vaporMesh.visible) {
    // a few metres behind the leading face, round the body, opening away from the flight direction
    vaporMesh.position.copy(_lead).addScaledVector(_vh, -6.0);
    vaporMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), _vh);
    vaporUni.intensity.value = vI;
  }
  return { mach, q };
}

// ---------------------------------------------------------------------------
// Starship (the upper stage) for the hot-staging prologue: stainless barrel,
// ogive nose, black heat shield on the belly half, four flaps (straight
// trailing edges, swept leading edges), aft skirt round three sea-level and
// three vacuum Raptors. Body axes as the booster: +X up the stack.

const SHIP = { barrel: 33.0, nose: 19.0, R: 4.5 };
const ship = new THREE.Group();
ship.visible = false;
scene.add(ship);
const shipEngines = [];
{
  // heat-shield tiles: hexagons (~0.3 m) with dark gaps and a few lighter replaced tiles
  const tileTex = (() => {
    const w = 1024, h = 1024, c = document.createElement('canvas');
    c.width = w; c.height = h;
    const g = c.getContext('2d');
    g.fillStyle = '#0d0d0f'; g.fillRect(0, 0, w, h);
    const r = 14, dx = r * Math.sqrt(3), dy = r * 1.5;
    for (let row = -1; row * dy < h + r; row++) {
      for (let col = -1; col * dx < w + dx; col++) {
        const cx = col * dx + (row % 2 ? dx / 2 : 0), cy = row * dy;
        const v = 30 + Math.floor(Math.random() * 10) + (Math.random() < 0.012 ? 70 : 0);
        g.fillStyle = `rgb(${v},${v},${v + 3})`;
        g.beginPath();
        for (let k = 0; k < 6; k++) {
          const a = Math.PI / 6 + k * Math.PI / 3;
          g.lineTo(cx + (r - 1.6) * Math.cos(a), cy + (r - 1.6) * Math.sin(a));
        }
        g.closePath(); g.fill();
      }
    }
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(4, 12); t.anisotropy = 8;
    return t;
  })();
  const tileMat = new THREE.MeshStandardMaterial({ map: tileTex, color: 0xffffff, metalness: 0.1, roughness: 0.82 });
  const R = SHIP.R, Lb = SHIP.barrel, Ln = SHIP.nose;
  const rho = (R * R + Ln * Ln) / (2 * R);
  // tangent ogive, sx measured from the nose's base: R at the base, 0 at the tip
  const ogive = (sx) => Math.sqrt(Math.max(rho * rho - sx * sx, 0)) + R - rho;
  // barrel + nose as one lathe profile (local Y up), split into a steel half and a tiled half
  // open aft skirt (no floor): the engines sit inside it, under a thrust bulkhead 3.6 m up
  const prof = [new THREE.Vector2(R - 0.08, 0), new THREE.Vector2(R, 0), new THREE.Vector2(R, Lb)];
  // blunted tip: a 0.5 m sphere tangent to the ogive's arc (same as rocketcfd's StarshipParams)
  const RT = 0.5, xsC = Math.sqrt((rho - RT) ** 2 - (rho - R) ** 2), xT = xsC * rho / (rho - RT);
  for (let k = 1; k <= 40; k++) { const sx = xT * k / 40; prof.push(new THREE.Vector2(ogive(sx), Lb + sx)); }
  for (let k = 1; k <= 12; k++) {                     // round the cap to the axis
    const a0 = Math.atan2(ogive(xT), xT - xsC), a = a0 * (1 - k / 12);
    prof.push(new THREE.Vector2(Math.max(RT * Math.sin(a), 0.001), Lb + xsC + RT * Math.cos(a)));
  }
  const half = (phi0, mat) => {
    const m = new THREE.Mesh(new THREE.LatheGeometry(prof, 48, phi0, Math.PI), mat);
    m.rotation.z = -Math.PI / 2;                        // lathe +Y -> body +X
    m.castShadow = true;
    ship.add(m);
  };
  half(Math.PI / 2, steelMat);                           // lee side (-Z: toward the staging camera)
  half(-Math.PI / 2, tileMat);                           // belly, the heat shield (+Z)
  {
    const inner = new THREE.Mesh(new THREE.CylinderGeometry(R - 0.06, R - 0.06, 3.6, 48, 1, true),
                                 new THREE.MeshStandardMaterial({ color: 0x2a2b2e, metalness: 0.5, roughness: 0.6, side: THREE.BackSide }));
    inner.rotation.z = -Math.PI / 2; inner.position.x = 1.8; ship.add(inner);
    const plate = new THREE.Mesh(new THREE.CircleGeometry(R - 0.06, 48),
                                 new THREE.MeshStandardMaterial({ color: 0x1d1e20, metalness: 0.5, roughness: 0.65, side: THREE.DoubleSide }));
    plate.rotation.y = Math.PI / 2; plate.position.x = 3.6; ship.add(plate);
  }
  // flaps: trapezoids in the (x, r) plane, extruded through their thickness
  // the root follows the hull (on the nose: the ogive at both ends of the root)
  const flap = (x0, x1, reach, taper, th, rootR, r0 = rootR, r1 = rootR) => {
    const sh = new THREE.Shape();
    const tip1 = x0 + taper * (x1 - x0);
    sh.moveTo(x0, r0 - 0.2); sh.lineTo(x1, r1 - 0.2); sh.lineTo(tip1, rootR + reach); sh.lineTo(x0, rootR + reach);
    sh.closePath();
    const g = new THREE.ExtrudeGeometry(sh, { depth: th, bevelEnabled: true, bevelThickness: 0.05, bevelSize: 0.05, bevelSegments: 1 });
    g.translate(0, 0, -th / 2);
    return g;
  };
  const flapMat = tileMat;
  // the forward flaps sit ~12 deg toward the lee (steel, -Z) side of the aft pair (V2 / V3 photos)
  const FWD_SHIFT = THREE.MathUtils.degToRad(12);
  for (const [x0, x1, reach, taper, th, rr, fwd] of [[2.5, 11.5, 3.6, 0.55, 0.35, R, false],
                                                     [Lb + 2.0, Lb + 8.5, 2.4, 0.45, 0.3, ogive(5.25), true]]) {
    const g = fwd ? flap(x0, x1, reach, taper, th, rr, ogive(x0 - Lb), ogive(x1 - Lb)) : flap(x0, x1, reach, taper, th, rr);
    for (const side of [1, -1]) {
      const m = new THREE.Mesh(g, flapMat);
      if (fwd) m.rotation.x = side > 0 ? -FWD_SHIFT : Math.PI + FWD_SHIFT;
      // shape (x, r) with r along +Y
      // the shape's r axis is +Y; the flaps sit at +/-Y, where the heat shield (+Z half) meets the steel
      if (side < 0 && !fwd) m.rotation.x = Math.PI;
      m.castShadow = true;
      ship.add(m);
    }
  }
  // side aerocovers (the raised fairings carrying the flap wiring) along the tile edge between the
  // aft and forward flaps, and a round hinge fairing along each flap root
  {
    const coverMat = new THREE.MeshStandardMaterial({ color: 0x2b2b2f, metalness: 0.2, roughness: 0.75 });
    const x0c = 11.0, x1c = Lb + 2.2;
    for (const side of [1, -1]) {
      const cover = new THREE.Mesh(new THREE.BoxGeometry(x1c - x0c, 0.55, 0.7), coverMat);
      cover.position.set(0.5 * (x0c + x1c), side * (R + 0.18), 0);
      ship.add(cover);
      for (const [xa, xb, ra, rb, fwd] of [[2.5, 11.5, R, R, false],
                                           [Lb + 2.0, Lb + 8.5, ogive(2.0), ogive(8.5), true]]) {
        // a capsule along the root line, which on the nose leans in with the ogive
        const p0 = new THREE.Vector3(xa, side * (ra + 0.12), 0), p1 = new THREE.Vector3(xb, side * (rb + 0.12), 0);
        const len = p0.distanceTo(p1);
        const hinge = new THREE.Mesh(new THREE.CapsuleGeometry(0.32, len, 4, 16), coverMat);
        hinge.position.copy(p0).add(p1).multiplyScalar(0.5);
        hinge.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p1.clone().sub(p0).normalize());
        if (fwd) {                                         // swung toward the lee with the flap
          const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), side > 0 ? -FWD_SHIFT : FWD_SHIFT);
          hinge.position.applyQuaternion(q); hinge.quaternion.premultiply(q);
        }
        ship.add(hinge);
      }
    }
  }
  // engines: 3 sea-level Raptors (exit 1.3 m) round the axis, 3 RVacs (2.3 m) outside
  const bell = (rExit, len) => {
    const pts = [];
    for (let k = 0; k <= 16; k++) { const u = k / 16; pts.push(new THREE.Vector2(0.35 + (rExit - 0.35) * Math.pow(u, 0.6), -u * len)); }
    return new THREE.LatheGeometry(pts, 28);
  };
  const eng = (r, azDeg, rExit, len, vac) => {
    const g = new THREE.Group();
    const a = THREE.MathUtils.degToRad(azDeg);
    g.position.set(len + 0.25, r * Math.cos(a), r * Math.sin(a));      // bell exits 0.25 m inside the skirt
    const b = new THREE.Mesh(bell(rExit, len), bellMat.clone());
    b.rotation.z = -Math.PI / 2; g.add(b);
    const pl = new THREE.Mesh(plumeGeo, plumeMaterial());
    pl.rotation.z = -Math.PI / 2; pl.position.x = -len + 0.1; pl.frustumCulled = false; pl.visible = false;
    pl.scale.set(1, rExit / 0.65, rExit / 0.65);
    const hLen = Math.max(3.6 - (len + 0.25), 0.05);
    if (hLen > 0.1) {
      const head = new THREE.Mesh(new THREE.CylinderGeometry(0.33, 0.38, hLen, 14), bellMat);
      head.rotation.z = -Math.PI / 2; head.position.x = hLen / 2; g.add(head);
    }
    g.add(pl); ship.add(g);
    shipEngines.push({ plume: pl, bell: b, u: plumeUniformsList[plumeUniformsList.length - 1], vac });
  };
  for (const az of [0, 120, 240]) eng(1.3, az, 0.65, 2.4, false);
  for (const az of [60, 180, 300]) eng(3.2, az, 1.15, 3.2, true);
}

// Reference CAD (viz3d/tools/refcad_export.py: the detailed Super Heavy and Starship models in
// rocketcfd's cad/ folder, as GLB). When present they replace the procedural hull, truss, chines,
// engines and ship; the plumes, the engine light and the animated grid fins stay (the fins take
// the model's own fin shape and move up into its sockets). ?procedural keeps the built-in models.
const REF = await (async () => {
  if (params.has('procedural')) return null;
  try {
    const r = await fetch('./assets/ref/ref.json');
    if (!r.ok) return null;
    const info = await r.json();
    const ld = new GLTFLoader();
    const get = async (n) => { try { return (await ld.loadAsync(`./assets/ref/${n}.glb`)).scene; } catch (e) { return null; } };
    return { info, booster: await get('booster'), ship: await get('ship'), fin: await get('gridfin') };
  } catch (e) { return null; }
})();
if (REF) {
  const vmat = (metal, rough) => new THREE.MeshStandardMaterial({ vertexColors: true, metalness: metal, roughness: rough });
  // cast shadows on the ground, but no self-shadowing: the dense CAD mesh shows shadow acne
  const dress = (root, mat) => { root.traverse((o) => { if (o.isMesh) { o.material = mat; o.castShadow = true; o.receiveShadow = false; } }); };
  if (REF.booster) {
    const keep = new Set([engineLight, ...engines.map((e) => e.group)]);
    booster.children.forEach((c) => { if (!keep.has(c) && !c.userData.finPivot) c.visible = false; });
    engines.forEach((e) => { e.group.children.forEach((c) => { if (c !== e.plume) c.visible = false; }); });
    dress(REF.booster, vmat(0.75, 0.32));
    REF.booster.position.x = X0;                       // the model's x is from the engine exits
    booster.add(REF.booster);
    if (REF.fin) {
      let finGeo = null;
      REF.fin.traverse((o) => { if (o.isMesh && !finGeo) finGeo = o.geometry; });
      const finRefMat = vmat(0.7, 0.4);
      finMeshes.forEach((f) => {
        f.geometry = finGeo; f.material = finRefMat;
        f.position.x = X0 + REF.info.fin_x;            // in the model's sockets
        f.parent.children.forEach((c) => { if (c !== f) c.visible = false; });   // its own sockets
      });
    }
  }
  if (REF.ship) {
    ship.children.forEach((c) => { if (!shipEngines.some((e) => e.plume.parent === c)) c.visible = false; });
    shipEngines.forEach((e) => { e.plume.parent.children.forEach((c) => { if (c !== e.plume) c.visible = false; }); });
    dress(REF.ship, vmat(0.55, 0.45));
    ship.add(REF.ship);
  }
}

// hot-stage glow: light and a venting fan at the hot stage, following the plates'
// gas temperature history from rocketcfd (viz3d/data/hotstage.json, written by
// tools/hotstage_export.py) or, without it, a start-up curve of the same shape
const HS = await (async () => {
  try { const r = await fetch('./data/hotstage.json'); if (r.ok) return await r.json(); } catch (e) { /* none */ }
  return null;
})();
function hotstageHeat(tms) {
  if (HS && HS.t_ms && HS.t_ms.length > 1) {
    const ts = HS.t_ms, Ts = HS.plates_T;
    const t = Math.min(tms, ts[ts.length - 1]);
    let k = 0; while (k < ts.length - 2 && ts[k + 1] < t) k++;
    const u = Math.min(1, Math.max(0, (t - ts[k]) / Math.max(ts[k + 1] - ts[k], 1e-9)));
    const T = Ts[k] + (Ts[k + 1] - Ts[k]) * u;
    return Math.min(1, Math.max(0, (T - 300) / 3000));
  }
  return THREE.MathUtils.smoothstep(tms, 0, 40);
}
const hsLight = new THREE.PointLight(0xff9a50, 0, 0, 2);
scene.add(hsLight);
const ventUni = { intensity: { value: 0 }, time: { value: 0 }, spread: { value: 0 } };
const ventMesh = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 96, 1, true), new THREE.ShaderMaterial({
  uniforms: ventUni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  vertexShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_vertex>
    uniform float spread; varying vec2 vUv;
    void main(){
      vUv = uv;
      vec3 p = position;
      float r = mix(4.7, 4.7 + 26.0*spread, uv.y);               // a fan: the gas leaving between the struts
      p.xz *= r; p.y *= 3.5 + 6.0*uv.y*spread;
      gl_Position = projectionMatrix*viewMatrix*modelMatrix*vec4(p,1.);
      #include <logdepthbuf_vertex>
    }`,
  fragmentShader: /* glsl */`
    #include <common>
    #include <logdepthbuf_pars_fragment>
    uniform float intensity, time; varying vec2 vUv;
    ${NOISE}
    void main(){
      #include <logdepthbuf_fragment>
      float struts = 0.55 + 0.45*cos(vUv.x*6.2831*16.);           // between the truss tubes
      float n = vnoise(vec2(vUv.x*40., vUv.y*5. - time*9.));
      float a = intensity * struts * (0.4 + 0.8*n) * pow(1. - vUv.y, 1.6);
      vec3 col = mix(vec3(1.0, 0.62, 0.3), vec3(0.6, 0.65, 1.0), vUv.y);
      gl_FragColor = vec4(col*a, a);
    }`
}));
ventMesh.frustumCulled = false; ventMesh.visible = false;
scene.add(ventMesh);

// prologue timeline [s of video]: stack coasting with the booster's centre
// engines; the ship's sea-level Raptors light, then the vacuum ones; the ship
// pulls away and the booster's engines shut down; then the mission film.
const PRO_S = 8.0, PRO_FRAMES = Math.round(PRO_S * (M.frames.fps || 30));
const PRO_IGN = 1.6, PRO_VAC = 2.6, PRO_SEP = 3.6, PRO_ACC = 22.0;
const st0 = stateAt(M.t[0]);
const axis0 = new THREE.Vector3(1, 0, 0).applyQuaternion(st0.q);
// tp: prologue time. With a rocketcfd separation ladder exported (HS.sep_t / sep_gap) the ship
// follows the gap the CFD forces give; beyond its end, or without it, a constant acceleration
function shipGap(tp) {
  if (tp < PRO_SEP) return 0.0;
  const ts = tp - PRO_SEP;
  if (HS && HS.sep_t && HS.sep_t.length > 1) {
    const T = HS.sep_t, G = HS.sep_gap, n = T.length;
    if (ts <= T[n - 1]) {
      let k = 0; while (k < n - 2 && T[k + 1] < ts) k++;
      return G[k] + (G[k + 1] - G[k]) * (ts - T[k]) / Math.max(T[k + 1] - T[k], 1e-9);
    }
    const v = (G[n - 1] - G[n - 2]) / Math.max(T[n - 1] - T[n - 2], 1e-9);
    return G[n - 1] + v * (ts - T[n - 1]) + 0.5 * PRO_ACC * (ts - T[n - 1]) ** 2;
  }
  return 0.5 * PRO_ACC * ts ** 2;
}
function placeShip(tp, worldT) {
  // worldT: time relative to the mission's t = 0 (negative in the prologue)
  const gap = shipGap(tp);
  ship.visible = gap < 6000;
  ship.position.copy(st0.p).addScaledVector(st0.v, worldT).addScaledVector(axis0, NOSE_X + 0.4 + gap);
  ship.quaternion.copy(st0.q);
  const slOn = tp > PRO_IGN, vacOn = tp > PRO_VAC;
  shipEngines.forEach((e) => {
    const on = e.vac ? vacOn : slOn;
    const thr = on ? Math.min(1, (tp - (e.vac ? PRO_VAC : PRO_IGN)) / 0.6) : 0;
    e.plume.visible = on;
    e.u.intensity.value = (0.25 + 0.75 * thr) * 0.55;
    // drawn as a partly expanded plume: the full high-altitude balloon would bury the stack
    e.u.time.value = tp; e.u.alt.value = 26000; e.u.len.value = 45 + 70 * thr;
    e.bell.material.emissive.setRGB(on ? 0.9 : 0, on ? 0.35 : 0, on ? 0.12 : 0);
    e.bell.material.emissiveIntensity = on ? 0.6 : 0;
  });
  // ship telemetry: the booster's velocity plus the separation acceleration along the axis
  {
    const rel = (shipGap(tp + 0.02) - shipGap(Math.max(tp - 0.02, 0))) / 0.04;   // the gap's rate
    const sv = st0.v.clone().addScaledVector(axis0, rel);
    $('sspd').innerHTML = `${fmt(sv.length() * 3.6)}<span class="u">KM/H</span>`;
    $('salt').innerHTML = `${fmt(ship.position.y / 1000, 1)}<span class="u">KM</span>`;
    const fade = tp < PRO_S ? 1 : Math.max(0, 1 - (tp - PRO_S - 10) / 2);
    $('shipcard').style.opacity = fade.toFixed(3);
  }
  // the hot stage while the plumes still hit it (they leave it as the gap opens)
  const heat = slOn ? hotstageHeat((tp - PRO_IGN) * 1000 * 0.04 + 40 * Math.min(1, (tp - PRO_IGN) / 1.2)) : 0;
  const near = 1 - THREE.MathUtils.smoothstep(gap, 3, 40);
  const top = new THREE.Vector3().copy(st0.p).addScaledVector(st0.v, worldT).addScaledVector(axis0, TOP_X + 1.5);
  hsLight.position.copy(top);
  hsLight.intensity = 1.2e4 * heat * near;
  ventMesh.visible = heat * near > 0.01;
  ventMesh.position.copy(top);
  ventMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis0);
  ventUni.intensity.value = 0.9 * heat * near;
  ventUni.spread.value = THREE.MathUtils.smoothstep(tp, PRO_IGN, PRO_IGN + 1.5);
  ventUni.time.value = tp;
}
function drawPrologue(tp) {
  const worldT = tp - PRO_S;
  const st = Object.assign({}, st0);
  st.p = st0.p.clone().addScaledVector(st0.v, worldT);
  st.t = M.t[0];
  booster.position.copy(st.p); booster.quaternion.copy(st0.q);
  finMeshes.forEach((f, c) => { f.rotation.z = THREE.MathUtils.degToRad(st0.fins[c]); });
  // the booster's centre engines run until the ship is clear
  const centreOn = tp < PRO_SEP + 0.8;
  engines.forEach((e, k) => {
    const [u, v] = M.engines.pos[k];
    const lit = centreOn && Math.hypot(u, v) < 0.4;
    e.plume.visible = lit;
    e.u.intensity.value = lit ? 0.5 : 0; e.u.time.value = tp; e.u.alt.value = 26000; e.u.len.value = 90;
    e.bell.material.emissiveIntensity = lit ? 0.6 : 0;
  });
  engineLight.intensity = 0;
  placeShip(tp, worldT);
  updateAeroEffects(st, tp);
  // camera: side-on at the hot stage, easing back and up the stack as the ship leaves
  const side = new THREE.Vector3(0, 1, 0).cross(axis0);
  if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
  side.normalize();
  const k = THREE.MathUtils.smoothstep(tp, PRO_SEP - 0.5, PRO_S);
  const look = new THREE.Vector3().copy(st.p).addScaledVector(axis0, TOP_X + 2 + 0.45 * shipGap(tp) * k);
  const dist = THREE.MathUtils.lerp(62, 260, k);
  camera.position.copy(look).addScaledVector(side, dist).addScaledVector(axis0, -12 + 30 * k)
    .add(new THREE.Vector3(0, 10, 0));
  camera.up.set(0, 1, 0); camera.lookAt(look);
  camera.fov = THREE.MathUtils.lerp(32, 36, k); camera.updateProjectionMatrix();
  if (params.has('shipview')) {
    // debug: look at the ship (body station bx above the hot stage) from az / el / distance
    const [az, el, d, bx] = params.get('shipview').split(',').map(Number);
    const tgt = new THREE.Vector3().copy(st.p).addScaledVector(axis0, TOP_X + bx);
    const up_ = axis0.clone(), s1 = side.clone(), s2 = new THREE.Vector3().crossVectors(axis0, side);
    camera.position.copy(tgt).addScaledVector(s1, d * Math.cos(el) * Math.cos(az))
      .addScaledVector(s2, d * Math.cos(el) * Math.sin(az)).addScaledVector(up_, d * Math.sin(el));
    camera.up.copy(axis0); camera.lookAt(tgt); camera.fov = 35; camera.updateProjectionMatrix();
  }
  const camAlt = camera.position.y + (camera.position.x ** 2 + camera.position.z ** 2) / (2 * R_EARTH);
  skyUniforms.camAlt.value = camAlt; skyUniforms.camPos.value.copy(camera.position);
  earthUniforms.camAlt.value = camAlt; earthUniforms.camPos.value.copy(camera.position);
  sky.position.copy(camera.position);
  bloom.strength = 0.5;
  composer.render();
  miniBooster.quaternion.copy(st0.q);
  attR.render(attScene, attCam);
  updateHud(st, 1, 0, 0);
  $('phase').textContent = tp < PRO_IGN ? 'STAGE SEPARATION' : 'HOT STAGING';
  $('warpx').textContent = '1×'; $('warpsub').textContent = 'REAL TIME';
}

// ---------------------------------------------------------------------------
// entry points

const F = M.frames;
const PROLOGUE = !params.has('noprologue');
window.FRAME_COUNT = F.t.length + (PROLOGUE ? PRO_FRAMES : 0);
const SHOT = F.shot || F.t.map(() => 0);
// start frame of the hold run / shot segment each frame belongs to
const runStart = (same) => {
  const out = new Int32Array(F.t.length);
  for (let k = 0; k < F.t.length; k++) out[k] = k > 0 && same(k - 1, k) ? out[k - 1] : k;
  return out;
};
const HOLD_START = runStart((a, b) => F.rate[a] === 0 && F.rate[b] === 0);
const SHOT_START = runStart((a, b) => SHOT[a] === SHOT[b]);
window.renderFrame = (k) => {
  if (PROLOGUE) {
    if (k < PRO_FRAMES) {
      const tp = Math.max(0, k) / F.fps;
      CUR_FRAME = -1e9;
      drawPrologue(tp);
      if (tp >= PRO_IGN && tp < PRO_SEP) showCallout('HOT STAGING', "Starship's Raptors light on the hot stage", tp - PRO_IGN);
      else if (tp >= PRO_SEP) showCallout('STAGE SEPARATION', 'Starship away', tp - PRO_SEP);
      else $('callout').style.opacity = 0;
      return true;
    }
    k -= PRO_FRAMES;
  }
  CUR_FRAME = k;
  k = Math.max(0, Math.min(F.t.length - 1, k));
  const holdT = F.rate[k] === 0 ? (k - HOLD_START[k]) / F.fps : 0;
  const shot = SHOT[k] || 0;
  drawAt(F.t[k], F.rate[k], k / F.fps, holdT, shot, (k - SHOT_START[k]) / F.fps);
  return true;
};

let controls = null;
if (!RENDER) {
  $('ui').style.display = 'flex';
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enabled = false;
  let frame = 0, playing = true;
  $('play').onclick = () => { playing = !playing; $('play').textContent = playing ? 'Pause' : 'Play'; };
  $('scrub').oninput = (e) => { frame = Math.round(e.target.value / 1000 * (window.FRAME_COUNT - 1)); };
  $('free').onchange = (e) => { controls.enabled = e.target.checked; };
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
  });
  let last = performance.now(), acc = 0;
  const loop = (now) => {
    const dt = Math.min((now - last) / 1000, 0.1); last = now;
    if (playing) { acc += dt * F.fps; const adv = Math.floor(acc); acc -= adv; frame = (frame + adv) % window.FRAME_COUNT; }
    window.renderFrame(frame);
    $('scrub').value = Math.round(1000 * frame / (window.FRAME_COUNT - 1));
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
window.READY = true;
