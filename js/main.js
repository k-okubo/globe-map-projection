const canvas = document.getElementById("c");
const loadingEl = document.getElementById("loading");
const projectionSel = document.getElementById("projection");
const graticuleChk = document.getElementById("graticule");
const centerChk = document.getElementById("center");
const datasetSel = document.getElementById("dataset");
const resetBtn = document.getElementById("reset");

/** WebGL2 setup */
const gl = canvas.getContext("webgl2", { antialias: true });
if (!gl) {
  alert("WebGL2 is not available in this browser.");
  throw new Error("WebGL2 not available");
}

function resizeCanvasToDisplaySize() {
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const w = Math.floor(canvas.clientWidth * dpr);
  const h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  gl.viewport(0, 0, canvas.width, canvas.height);
  return { w: canvas.width, h: canvas.height };
}

async function fetchText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Failed to fetch ${url}: ${r.status}`);
  return await r.text();
}

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Failed to fetch ${url}: ${r.status}`);
  return await r.json();
}

function compileShader(type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error:\n${log}`);
  }
  return sh;
}

function createProgram(vsSource, fsSource) {
  const vs = compileShader(gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error:\n${log}`);
  }
  return prog;
}

/**
 * Projection registry (add projections later by extending this table)
 * Shader uses u_projection int.
 */
const PROJECTIONS = {
  equirect: { id: 0, dragScaleX: 1.0, dragScaleY: 1.0 },
  mercator: { id: 1, dragScaleX: 2.0, dragScaleY: 1.8 },
};

let map_program;
let screen_program;
let u_rotLoc, u_scaleLoc, u_aspectLoc, u_projectionLoc;

let vaoGeo = null;
let geoCount = 0;

let vaoGrat = null;
let gratCount = 0;

let vaoEquator = null;
let equatorCount = 0;

let vaoCenterLines = null;
let centerLinesCount = 0;

let scale = 1.0;

// Rotation matrix (mat3) stored column-major
let rot = mat3Identity();

// Drag state
let dragging = false;
let lastX = 0;
let lastY = 0;

// Touch state
let touchMode = "none"; // "none" | "drag" | "pinch"
let lastTouchX = 0;
let lastTouchY = 0;
let lastPinchDist = 0;

// ---------- Math helpers (minimal) ----------
function mat3Identity() {
  // column-major
  return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
}

function mat3Mul(a, b) {
  // c = a*b (both column-major)
  const c = new Float32Array(9);
  for (let col = 0; col < 3; col++) {
    for (let row = 0; row < 3; row++) {
      c[col * 3 + row] =
        a[0 * 3 + row] * b[col * 3 + 0] + a[1 * 3 + row] * b[col * 3 + 1] + a[2 * 3 + row] * b[col * 3 + 2];
    }
  }
  return c;
}

function mat3RotX(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return new Float32Array([1, 0, 0, 0, c, s, 0, -s, c]);
}

function mat3RotY(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return new Float32Array([c, 0, -s, 0, 1, 0, s, 0, c]);
}

function mat3RotZ(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return new Float32Array([c, s, 0, -s, c, 0, 0, 0, 1]);
}

function mat3RotN(rad, nx, ny, nz) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const t = 1 - c;

  return new Float32Array([
    t * nx * nx + c,
    t * nx * ny + s * nz,
    t * nz * nx - s * ny,

    t * nx * ny - s * nz,
    t * ny * ny + c,
    t * ny * nz + s * nx,

    t * nz * nx + s * ny,
    t * ny * nz - s * nx,
    t * nz * nz + c,
  ]);
}

function clamp(x, a, b) {
  return Math.max(a, Math.min(b, x));
}

// lon/lat degrees -> xyz on unit sphere (same convention as shader)
function lonLatDegToXYZ(lonDeg, latDeg) {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const cl = Math.cos(lat);
  const x = cl * Math.cos(lon);
  const y = Math.sin(lat);
  const z = cl * Math.sin(lon);
  return [x, y, z];
}

/**
 * Build segment-expanded line buffers for seam-discard in shader.
 * For each segment (p[i] -> p[i+1]) we emit two vertices for GL.LINES:
 *   v0: pos=p[i], partner=p[i+1]
 *   v1: pos=p[i+1], partner=p[i]
 *
 * Each vertex: (a_pos.xyz, a_partner.xyz, a_kind)
 */
function buildLineSegmentsFromLonLatLines(lines, kindValue) {
  const out = [];
  for (const line of lines) {
    for (let i = 0; i + 1 < line.length; i++) {
      const p0 = line[i];
      const p1 = line[i + 1];
      const v0 = lonLatDegToXYZ(p0[0], p0[1]);
      const v1 = lonLatDegToXYZ(p1[0], p1[1]);
      // vertex 0
      out.push(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], kindValue);
      // vertex 1
      out.push(v1[0], v1[1], v1[2], v0[0], v0[1], v0[2], kindValue);
    }
  }
  return new Float32Array(out);
}

function createVAOFromInterleaved(buffer) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, buffer, gl.STATIC_DRAW);

  const stride = (3 + 3 + 1) * 4; // float bytes
  let offset = 0;

  // a_pos (loc=0)
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, offset);
  offset += 3 * 4;

  // a_partner (loc=1)
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, offset);
  offset += 3 * 4;

  // a_kind (loc=2)
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 1, gl.FLOAT, false, stride, offset);

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return { vao, vbo };
}

function buildLineSegmentsFrom2DLines(lines) {
  const out = [];
  for (const line of lines) {
    for (let i = 0; i + 1 < line.length; i++) {
      const p0 = line[i];
      const p1 = line[i + 1];
      // vertex 0
      out.push(p0[0], p0[1]);
      // vertex 1
      out.push(p1[0], p1[1]);
    }
  }
  return new Float32Array(out);
}

function createVAOFrom2DInterleaved(buffer) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, buffer, gl.STATIC_DRAW);

  const stride = 2 * 4; // float bytes
  let offset = 0;

  // a_pos (loc=0)
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, offset);
  offset += 2 * 4;

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return { vao, vbo };
}

// ---------- Graticule generation ----------
function buildGraticule(stepDeg = 10) {
  const lines = [];

  // Meridians: lon fixed, lat from -90 to 90
  for (let lon = -180; lon <= 180; lon += stepDeg) {
    const pts = [];
    for (let lat = -90; lat <= 90; lat += 1) pts.push([lon, lat]);
    lines.push(pts);
  }

  // Parallels: lat fixed, lon from -180 to 180
  for (let lat = -90; lat <= 90; lat += stepDeg) {
    const pts = [];
    for (let lon = -180; lon <= 180; lon += 1) pts.push([lon, lat]);
    lines.push(pts);
  }

  return lines;
}

function buildEquator() {
  const pts = [];
  for (let lon = -180; lon <= 180; lon += 1) pts.push([lon, 0]);
  return [pts];
}

function buildCenterLines() {
  const lines = [];
  lines.push([[0, -1], [0, 1]]); // center vertical
  lines.push([[-1, 0], [1, 0]]); // center horizontal
  return lines;
}

// ---------- Interaction handling ----------
function touchDistance(t0, t1) {
  const dx = t0.clientX - t1.clientX;
  const dy = t0.clientY - t1.clientY;
  return Math.hypot(dx, dy);
}

function moveCursor(dx, dy, clientX) {
  const proj = PROJECTIONS[projectionSel.value] ?? PROJECTIONS.equirect;

  // Make rotation sensitivity consistent with zoom:
  // zoom in (scale up) => smaller rotation per pixel
  const s = Math.max(0.001, scale);

  // x position in canvas
  const rect = canvas.getBoundingClientRect();
  const hx = (clientX - rect.width / 2) / (rect.height / 2);  // hx in [-w/h, w/h]
  const px = (hx * proj.dragScaleX) / s;  // projected x position

  // rotation axis for north/south movement
  const narg = (px + 1.0) * (Math.PI / 2.0);
  const nx = Math.cos(narg);
  const nz = Math.sin(narg);

  // Decide rotation amounts from mouse movement + projection.
  // dx -> rotate around Y (east/west), dy -> rotate around XZ (north/south)
  const rotW = ((-dx / canvas.clientHeight) * Math.PI * proj.dragScaleX) / s;
  const rotH = ((-dy / canvas.clientHeight) * Math.PI * proj.dragScaleY) / s;

  // Apply new rotation on the left (so it feels like "drag the map")
  rot = mat3Mul(mat3RotY(rotW), rot);
  rot = mat3Mul(mat3RotN(rotH, nx, 0, nz), rot);

  draw();
}

function scaleAt(factor) {
  scale *= factor;
  scale = clamp(scale, 0.35, 8.0);
  draw();
}

// ---------- Load & init ----------
async function init() {
  const [mvs, mfs] = await Promise.all([fetchText("./shaders/map.vert"), fetchText("./shaders/map.frag")]);

  map_program = createProgram(mvs, mfs);
  gl.useProgram(map_program);

  // Uniform locations
  u_rotLoc = gl.getUniformLocation(map_program, "u_rot");
  u_scaleLoc = gl.getUniformLocation(map_program, "u_scale");
  u_aspectLoc = gl.getUniformLocation(map_program, "u_aspect");
  u_projectionLoc = gl.getUniformLocation(map_program, "u_projection");

  // Static graticule
  const gratLines = buildGraticule(10);
  const gratBuf = buildLineSegmentsFromLonLatLines(gratLines, 1.0);
  const gratObj = createVAOFromInterleaved(gratBuf);
  vaoGrat = gratObj.vao;
  gratCount = gratBuf.length / 7;

  // Equator
  const eqLines = buildEquator();
  const eqBuf = buildLineSegmentsFromLonLatLines(eqLines, 2.0);
  const eqObj = createVAOFromInterleaved(eqBuf);
  vaoEquator = eqObj.vao;
  equatorCount = eqBuf.length / 7;

  const [svs, sfs] = await Promise.all([fetchText("./shaders/screen.vert"), fetchText("./shaders/screen.frag")]);
  screen_program = createProgram(svs, sfs);

  // Center Lines
  const centerLines = buildCenterLines();
  const centerBuf = buildLineSegmentsFrom2DLines(centerLines);
  const centerObj = createVAOFrom2DInterleaved(centerBuf);
  vaoCenterLines = centerObj.vao;
  centerLinesCount = centerBuf.length / 2;

  // Load GeoJSON initially
  await loadGeoJSON(datasetSel.value);

  // UI events
  projectionSel.addEventListener("change", () => draw());
  graticuleChk.addEventListener("change", () => draw());
  centerChk.addEventListener("change", () => draw());
  datasetSel.addEventListener("change", async () => {
    await loadGeoJSON(datasetSel.value);
    draw();
  });
  resetBtn.addEventListener("click", () => {
    scale = 1.0;
    rot = mat3Identity();
    draw();
  });

  // Mouse interactions
  canvas.addEventListener("mousedown", (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => (dragging = false));
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;

    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    moveCursor(dx, dy, e.clientX);
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const delta = Math.sign(e.deltaY);
      const factor = Math.pow(1.08, -delta); // wheel up => zoom in
      scaleAt(factor);
    },
    { passive: false }
  );

  canvas.addEventListener(
    "touchstart",
    (e) => {
      e.preventDefault();

      if (e.touches.length === 1) {
        // 1-finger drag
        touchMode = "drag";
        lastTouchX = e.touches[0].clientX;
        lastTouchY = e.touches[0].clientY;
      } else if (e.touches.length === 2) {
        // pinch start
        touchMode = "pinch";
        lastPinchDist = touchDistance(e.touches[0], e.touches[1]);
      }
    },
    { passive: false }
  );

  canvas.addEventListener(
    "touchmove",
    (e) => {
      e.preventDefault();

      const proj = PROJECTIONS[projectionSel.value] ?? PROJECTIONS.equirect;
      const { h } = resizeCanvasToDisplaySize();

      if (touchMode === "drag" && e.touches.length === 1) {
        const t = e.touches[0];
        const dx = t.clientX - lastTouchX;
        const dy = t.clientY - lastTouchY;
        lastTouchX = t.clientX;
        lastTouchY = t.clientY;

        moveCursor(dx, dy, t.clientX);
      }

      if (touchMode === "pinch" && e.touches.length === 2) {
        const d = touchDistance(e.touches[0], e.touches[1]);
        const factor = d / lastPinchDist;
        lastPinchDist = d;
        scaleAt(factor);
      }
    },
    { passive: false }
  );

  canvas.addEventListener("touchend", (e) => {
    if (e.touches.length === 0) {
      touchMode = "none";
    } else if (e.touches.length === 1) {
      touchMode = "drag";
      lastTouchX = e.touches[0].clientX;
      lastTouchY = e.touches[0].clientY;
    }
  });

  canvas.addEventListener("touchcancel", () => {
    touchMode = "none";
  });

  window.addEventListener("resize", draw);

  // First draw
  draw();
}

async function loadGeoJSON(url) {
  loadingEl.style.display = "flex";
  try {
    const geo = await fetchJSON(url);

    // Collect LineString coordinate arrays: each is [[lon,lat],...]
    const lines = [];

    function addGeometry(g) {
      if (!g) return;

      switch (g.type) {
        case "LineString":
          // coordinates: [[lon,lat], ...]
          if (Array.isArray(g.coordinates)) lines.push(g.coordinates);
          break;

        case "MultiLineString":
          // coordinates: [ [[lon,lat],...], [[lon,lat],...], ... ]
          if (Array.isArray(g.coordinates)) {
            for (const line of g.coordinates) {
              if (Array.isArray(line)) lines.push(line);
            }
          }
          break;

        // Optional: if you later want to support these, recurse here.
        // case "GeometryCollection":
        //   for (const gg of g.geometries ?? []) addGeometry(gg);
        //   break;

        default:
          // ignore others (as per your assumptions)
          break;
      }
    }

    if (geo.type === "FeatureCollection") {
      for (const f of geo.features ?? []) addGeometry(f.geometry);
    } else if (geo.type === "Feature") {
      addGeometry(geo.geometry);
    } else {
      addGeometry(geo);
    }

    const buf = buildLineSegmentsFromLonLatLines(lines, 0.0);

    if (vaoGeo) gl.deleteVertexArray(vaoGeo);
    const obj = createVAOFromInterleaved(buf);
    vaoGeo = obj.vao;
    geoCount = buf.length / 7;
  } finally {
    loadingEl.style.display = "none";
  }
}

function draw() {
  const { w, h } = resizeCanvasToDisplaySize();

  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);

  gl.clearColor(0.04, 0.05, 0.08, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT);

  gl.useProgram(map_program);

  // uniforms
  gl.uniformMatrix3fv(u_rotLoc, false, rot);
  gl.uniform1f(u_scaleLoc, scale);
  gl.uniform2f(u_aspectLoc, w / h, 1.0);

  const proj = PROJECTIONS[projectionSel.value] ?? PROJECTIONS.equirect;
  gl.uniform1i(u_projectionLoc, proj.id);

  // (Line width is often clamped to 1 on many platforms.)
  // We'll rely mostly on color for emphasis (equator).
  gl.lineWidth(1);

  // Draw graticule
  if (graticuleChk.checked) {
    gl.bindVertexArray(vaoGrat);
    gl.drawArrays(gl.LINES, 0, gratCount);

    gl.bindVertexArray(vaoEquator);
    gl.drawArrays(gl.LINES, 0, equatorCount);
  }

  // Draw GeoJSON
  if (vaoGeo && geoCount > 0) {
    gl.bindVertexArray(vaoGeo);
    gl.drawArrays(gl.LINES, 0, geoCount);
  }

  // Draw Center Lines
  if (centerChk.checked) {
    gl.useProgram(screen_program);
    gl.bindVertexArray(vaoCenterLines);
    gl.lineWidth(2);
    gl.drawArrays(gl.LINES, 0, centerLinesCount);
  }

  gl.bindVertexArray(null);
}

init().catch((e) => {
  console.error(e);
  alert(String(e?.message ?? e));
});
