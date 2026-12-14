// WebGL viewer for the packed Gaussian previews returned by /api/points.
function mul(a, b) { const o = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }
function persp(fov, asp, n, f) { const t = 1 / Math.tan(fov / 2);
  return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]); }
function lookAt(e, c, u) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const nrm = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = nrm(sub(e, c)), x = nrm(cross(u, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
}


export function createViewer(canvas) {
  const gl = canvas.getContext("webgl", {antialias:true});
  if (!gl) throw Error("WebGL is unavailable. You can still export the result.");
  let prog, animation, buffers = [];
  const view = {n:0, spin:false, radius:1, dist:3};
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, `
    attribute vec3 p; attribute float s; attribute vec4 c;
    uniform mat4 mvp; uniform float f; varying vec4 vc;
    void main() { vec4 q = mvp * vec4(p, 1.0); gl_Position = q;
      gl_PointSize = clamp(f * s * 3.0 / q.w, 1.8, 24.0); vc = c; }`));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `
    precision mediump float; varying vec4 vc;
    void main() { vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25 || vc.a < 0.12) discard;
      gl_FragColor = vec4(vc.rgb, 1.0); }`));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw Error("WebGL shader setup failed.");
  gl.enable(gl.DEPTH_TEST);

  // The floor is in the same world coordinates as the PLY, including during orbit.
  const floor = gl.createProgram();
  gl.attachShader(floor, sh(gl.VERTEX_SHADER, `
    attribute vec2 cell; uniform mat4 mvp; uniform vec3 origin; uniform float radius;
    varying vec2 pos;
    void main() {
      pos = cell;
      gl_Position = mvp * vec4(origin + vec3(cell.x, 0., cell.y) * radius, 1.);
    }`));
  gl.attachShader(floor, sh(gl.FRAGMENT_SHADER, `
    precision mediump float; varying vec2 pos;
    void main() {
      float a = 0.17 * (1.0 - smoothstep(0.8, 2.8, length(pos)));
      gl_FragColor = vec4(vec3(0.72, 0.77, 0.84) * a, a);
    }`));
  gl.linkProgram(floor);
  const lines = [], gridBuffer = gl.createBuffer();
  for (let i=-18;i<=18;i++) lines.push(-3,i/6, 3,i/6, i/6,-3, i/6,3);
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
  const cell = gl.getAttribLocation(floor, "cell");
  const attributes = [];
  function drawFloor(mvp) {
    gl.useProgram(floor);
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuffer);
    gl.enableVertexAttribArray(cell);
    gl.vertexAttribPointer(cell,2,gl.FLOAT,false,0,0);
    gl.uniform3fv(gl.getUniformLocation(floor,"origin"), view.origin);
    gl.uniform1f(gl.getUniformLocation(floor,"radius"), view.radius);
    gl.uniformMatrix4fv(gl.getUniformLocation(floor,"mvp"),false,mvp);
    gl.depthMask(false);
    gl.drawArrays(gl.LINES,0,lines.length/2);
    gl.depthMask(true);
    gl.disableVertexAttribArray(cell);
  }

  function draw() {
    cancelAnimationFrame(animation);
    if (canvas.hidden || !canvas.clientWidth || !canvas.clientHeight) return;
    const dpr = Math.min(devicePixelRatio,2), W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!view.n) return;
    if (view.spin) {
      view.theta += .004;
      animation = requestAnimationFrame(draw);
    }
    const t = view.target, d = view.dist;
    const eye = [t[0] + d * Math.cos(view.phi) * Math.sin(view.theta), t[1] + d * Math.sin(view.phi), t[2] + d * Math.cos(view.phi) * Math.cos(view.theta)];
    const fov = 0.8;
    const mvp = mul(persp(fov, W / H, view.radius * 0.01, view.radius * 30), lookAt(eye, t, [0, 1, 0]));
    // Screen-space pan in clip coordinates.
    for (let i=0; i<16; i+=4) {
      mvp[i] += mvp[i+3] * 2 * view.x / canvas.clientWidth;
      mvp[i+1] -= mvp[i+3] * 2 * view.y / canvas.clientHeight;
    }
    if(view.grid) drawFloor(mvp);
    gl.useProgram(prog);
    for (const {loc, b, comps, type, norm} of attributes) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, comps, type, norm, 0, 0);
    }
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, "mvp"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(prog, "f"), H / (2 * Math.tan(fov / 2)));
    gl.drawArrays(gl.POINTS, 0, view.n);
  }

  function reset() {
    view.x = view.y = 0;
    view.theta = .78; view.phi = .67;
    view.home = view.radius * Math.max(2.65, 2.62 * canvas.clientHeight / Math.max(1,canvas.clientWidth));
    view.dist = view.home;
    draw();
  }

  function open(buf) {
    gl.useProgram(prog);
    const n = new Uint32Array(buf, 0, 1)[0];
    if (!n || buf.byteLength !== 4 + n * 20) throw Error("No visible points in this world.");
    for (const buffer of buffers) gl.deleteBuffer(buffer);
    buffers = []; attributes.length = 0;
    const xyz = new Float32Array(buf, 4, n * 3), size = new Float32Array(buf, 4 + n * 12, n), rgba = new Uint8Array(buf, 4 + n * 16, n * 4);
    const bind = (name, data, comps, type, norm) => {
      const b = gl.createBuffer(); buffers.push(b); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      attributes.push({loc:gl.getAttribLocation(prog, name), b, comps, type, norm});
    };
    bind("p", xyz, 3, gl.FLOAT, false); bind("s", size, 1, gl.FLOAT, false); bind("c", rgba, 4, gl.UNSIGNED_BYTE, true);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = xyz[i * 3 + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    view.target = [0, 1, 2].map(k => (lo[k] + hi[k]) / 2);
    view.origin = [view.target[0],lo[1],view.target[2]];
    view.radius = Math.max(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2, 1e-3);
    view.n = n; reset();
    return n;
  }
  new ResizeObserver(draw).observe(canvas);
  return {
    open, reset, draw,
    grid(enabled) { view.grid = enabled; draw(); },
    pan(x,y) { view.x += x; view.y += y; draw(); },
    orbit(x,y) { view.theta -= x*.006; view.phi = Math.max(-1.5, Math.min(1.56, view.phi + y*.006)); draw(); },
    spin(on) { view.spin = on; draw(); },
    top() { view.phi = 1.56; view.theta = 0; draw(); },
    scale(factor) { view.dist = Math.max(view.radius*.15,Math.min(view.radius*20,view.dist/factor)); draw(); },
    get zoom() { return view.home/view.dist; }
  };
}
