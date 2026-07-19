// Raw WebGPU inference for the 50.6M-parameter physics transformer.
// The dispatch-chain design and group-int8 layout are adapted from
// https://github.com/N8python/claude-recital (MIT).

const DIM = 512;
const NL = 11;
const NH = 4;
const NKV = 2;
const HD = 128;
const FF = 1536;
const VOCAB = 15629;
const CODEBOOK = 15625;
const BOS = 15625;
const EOS = 15626;
const FRAME_START = 15628;
const MAXT = 4162;
const FRAMES = 64;
const TOKENS_PER_FRAME = 64;
const FRAME_STRIDE = 65;
const CHAIN = 16;
const GROUP_SIZE = 64;
const CS = 512;
const NCH = Math.ceil(MAXT / CS);
const PT_STRIDE = 132;

const WG_FAST = `
struct S { pos: u32, step: u32 };
struct D { m: u32, k: u32, ng: u32 };
struct SP { temp: f32, minp: f32, force: f32, pad: f32 };
`;

const WG_EMBED_GATHER_Q8 = WG_FAST + `
@group(0) @binding(0) var<storage, read> st: S;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> w8: array<u32>;
@group(0) @binding(3) var<storage, read> mt: array<u32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= ${DIM}u) { return; }
  let row = ids[st.step];
  let word = w8[row * ${DIM / 4}u + k / 4u];
  let shift = (3u - (k & 3u)) * 8u;
  let q = f32(i32(word << shift) >> 24u);
  let packed = mt[row * ${DIM / GROUP_SIZE}u + k / ${GROUP_SIZE}u];
  let scale = bitcast<f32>(packed & 0xFFFF0000u);
  let bias = bitcast<f32>(packed << 16u);
  x[k] = scale * q + bias;
}`;

const WG_MVQ_LN = WG_FAST + `
@group(0) @binding(0) var<uniform> d: D;
@group(0) @binding(1) var<storage, read> w8: array<u32>;
@group(0) @binding(2) var<storage, read> mt: array<u32>;
@group(0) @binding(3) var<storage, read> lnw: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> xs: array<f32, ${FF}>;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  var sq = 0.0;
  for (var i = lid.x; i < d.k; i += 64u) { let v = x[i]; xs[i] = v; sq += v * v; }
  part[lid.x] = sq; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid.x < s) { part[lid.x] += part[lid.x + s]; }
    workgroupBarrier();
  }
  let rms = inverseSqrt(part[0] / f32(d.k) + 1e-6);
  for (var i = lid.x; i < d.k; i += 64u) { xs[i] = xs[i] * rms * lnw[i]; }
  workgroupBarrier();
  let m = wg.x * 64u + lid.x;
  if (m >= d.m) { return; }
  var acc = 0.0;
  let rowW = m * (d.k / 4u);
  for (var g = 0u; g < d.ng; g++) {
    let packed = mt[m * d.ng + g];
    let scale = bitcast<f32>(packed & 0xFFFF0000u);
    let bias = bitcast<f32>(packed << 16u);
    var qa = 0.0;
    var xa = 0.0;
    for (var t = 0u; t < 16u; t++) {
      let word = w8[rowW + g * 16u + t];
      let k0 = g * 64u + t * 4u;
      qa += f32(i32(word << 24u) >> 24u) * xs[k0]
          + f32(i32(word << 16u) >> 24u) * xs[k0 + 1u]
          + f32(i32(word << 8u) >> 24u) * xs[k0 + 2u]
          + f32(i32(word) >> 24u) * xs[k0 + 3u];
      xa += xs[k0] + xs[k0 + 1u] + xs[k0 + 2u] + xs[k0 + 3u];
    }
    acc += scale * qa + bias * xa;
  }
  y[m] = acc;
}`;

const WG_MVQ_EPI = (loadExpression, addOutput) => WG_FAST + `
@group(0) @binding(0) var<uniform> d: D;
@group(0) @binding(1) var<storage, read> w8: array<u32>;
@group(0) @binding(2) var<storage, read> mt: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> xs: array<f32, ${FF}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  for (var i = lid.x; i < d.k; i += 64u) { xs[i] = ${loadExpression}; }
  workgroupBarrier();
  let m = wg.x * 64u + lid.x;
  if (m >= d.m) { return; }
  var acc = 0.0;
  let rowW = m * (d.k / 4u);
  for (var g = 0u; g < d.ng; g++) {
    let packed = mt[m * d.ng + g];
    let scale = bitcast<f32>(packed & 0xFFFF0000u);
    let bias = bitcast<f32>(packed << 16u);
    var qa = 0.0;
    var xa = 0.0;
    for (var t = 0u; t < 16u; t++) {
      let word = w8[rowW + g * 16u + t];
      let k0 = g * 64u + t * 4u;
      qa += f32(i32(word << 24u) >> 24u) * xs[k0]
          + f32(i32(word << 16u) >> 24u) * xs[k0 + 1u]
          + f32(i32(word << 8u) >> 24u) * xs[k0 + 2u]
          + f32(i32(word) >> 24u) * xs[k0 + 3u];
      xa += xs[k0] + xs[k0 + 1u] + xs[k0 + 2u] + xs[k0 + 3u];
    }
    acc += scale * qa + bias * xa;
  }
  ${addOutput ? "y[m] = y[m] + acc;" : "y[m] = acc;"}
}`;

const kvEnable = (f16) => f16 ? "enable f16;\n" : "";
const kvType = (f16) => f16 ? "f16" : "f32";

const makeQkNormRope = (f16) => kvEnable(f16) + WG_FAST + `
@group(0) @binding(0) var<storage, read> st: S;
@group(0) @binding(1) var<storage, read> invf: array<f32>;
@group(0) @binding(2) var<storage, read> qnw: array<f32>;
@group(0) @binding(3) var<storage, read> knw: array<f32>;
@group(0) @binding(4) var<storage, read> qkv: array<f32>;
@group(0) @binding(5) var<storage, read_write> q2: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<${kvType(f16)}>;
@group(0) @binding(7) var<storage, read_write> vc: array<${kvType(f16)}>;
var<workgroup> part: array<f32, ${HD}>;
var<workgroup> hbuf: array<f32, ${HD}>;
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wg.x;
  if (h >= ${NH + NKV}u) {
    let i = (h - ${NH + NKV}u) * ${HD}u + lid.x;
    vc[st.pos * ${NKV * HD}u + i] = ${kvType(f16)}(qkv[${NH * HD + NKV * HD}u + i]);
    return;
  }
  let isK = h >= ${NH}u;
  let src = select(h * ${HD}u, ${NH * HD}u + (h - ${NH}u) * ${HD}u, isK);
  let v = qkv[src + lid.x];
  part[lid.x] = v * v;
  workgroupBarrier();
  for (var s = ${HD / 2}u; s > 0u; s >>= 1u) {
    if (lid.x < s) { part[lid.x] += part[lid.x + s]; }
    workgroupBarrier();
  }
  let rms = inverseSqrt(part[0] / ${HD}.0 + 1e-6);
  let w = select(qnw[lid.x], knw[lid.x], isK);
  hbuf[lid.x] = v * rms * w;
  workgroupBarrier();
  let angle = f32(st.pos) * invf[lid.x % ${HD / 2}u];
  var rotated: f32;
  if (lid.x < ${HD / 2}u) { rotated = -hbuf[lid.x + ${HD / 2}u]; }
  else { rotated = hbuf[lid.x - ${HD / 2}u]; }
  let out = hbuf[lid.x] * cos(angle) + rotated * sin(angle);
  if (isK) {
    kc[st.pos * ${NKV * HD}u + (h - ${NH}u) * ${HD}u + lid.x] = ${kvType(f16)}(out);
  } else {
    q2[h * ${HD}u + lid.x] = out;
  }
}`;

const makeAttention = (f16) => kvEnable(f16) + WG_FAST + `
@group(0) @binding(0) var<storage, read> st: S;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kc: array<vec4<${kvType(f16)}>>;
@group(0) @binding(3) var<storage, read> vc: array<vec4<${kvType(f16)}>>;
@group(0) @binding(4) var<storage, read_write> partial: array<f32>;
var<workgroup> qs: array<vec4<f32>, ${HD / 4}>;
var<workgroup> scores: array<f32, ${CS}>;
var<workgroup> reduction: array<f32, 256>;
var<workgroup> values: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wg.x / ${NCH}u;
  let chunk = wg.x % ${NCH}u;
  let kvHead = head / ${NH / NKV}u;
  let total = st.pos + 1u;
  let start = chunk * ${CS}u;
  let base = wg.x * ${PT_STRIDE}u;
  if (start >= total) {
    if (lid.x == 0u) { partial[base] = -1e30; partial[base + 1u] = 0.0; }
    return;
  }
  let count = min(${CS}u, total - start);
  if (lid.x < ${HD / 4}u) { qs[lid.x] = q[head * ${HD / 4}u + lid.x]; }
  workgroupBarrier();
  for (var i = lid.x; i < count; i += 256u) {
    let kb = (start + i) * ${NKV * HD / 4}u + kvHead * ${HD / 4}u;
    var score = 0.0;
    for (var j = 0u; j < ${HD / 4}u; j++) {
      score += dot(vec4<f32>(kc[kb + j]), qs[j]);
    }
    scores[i] = score * ${1 / Math.sqrt(HD)};
  }
  workgroupBarrier();
  var localMax = -1e30;
  for (var i = lid.x; i < count; i += 256u) { localMax = max(localMax, scores[i]); }
  reduction[lid.x] = localMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) { reduction[lid.x] = max(reduction[lid.x], reduction[lid.x + s]); }
    workgroupBarrier();
  }
  let peak = reduction[0];
  var localSum = 0.0;
  for (var i = lid.x; i < count; i += 256u) {
    let weight = exp(scores[i] - peak);
    scores[i] = weight;
    localSum += weight;
  }
  reduction[lid.x] = localSum;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) { reduction[lid.x] += reduction[lid.x + s]; }
    workgroupBarrier();
  }
  let dimension = lid.x % ${HD / 4}u;
  let lane = lid.x / ${HD / 4}u;
  var acc = vec4<f32>(0.0);
  for (var i = lane; i < count; i += 8u) {
    let vb = (start + i) * ${NKV * HD / 4}u + kvHead * ${HD / 4}u + dimension;
    acc += scores[i] * vec4<f32>(vc[vb]);
  }
  values[lid.x] = acc;
  workgroupBarrier();
  if (lid.x < ${HD / 4}u) {
    var sum4 = values[lid.x];
    for (var lane2 = 1u; lane2 < 8u; lane2++) {
      sum4 += values[lane2 * ${HD / 4}u + lid.x];
    }
    let ob = base + 4u + lid.x * 4u;
    partial[ob] = sum4.x;
    partial[ob + 1u] = sum4.y;
    partial[ob + 2u] = sum4.z;
    partial[ob + 3u] = sum4.w;
  }
  if (lid.x == 0u) { partial[base] = peak; partial[base + 1u] = reduction[0]; }
}`;

const WG_MVQ_O = WG_FAST + `
@group(0) @binding(0) var<uniform> d: D;
@group(0) @binding(1) var<storage, read> w8: array<u32>;
@group(0) @binding(2) var<storage, read> mt: array<u32>;
@group(0) @binding(3) var<storage, read> partial: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> st: S;
var<workgroup> xs: array<f32, ${FF}>;
fn combine(i: u32) -> f32 {
  let head = i / ${HD}u;
  let dimension = i % ${HD}u;
  let used = min(${NCH}u, (st.pos + ${CS}u) / ${CS}u);
  var peak = -1e30;
  for (var c = 0u; c < used; c++) {
    peak = max(peak, partial[(head * ${NCH}u + c) * ${PT_STRIDE}u]);
  }
  var normalizer = 0.0;
  var output = 0.0;
  for (var c = 0u; c < used; c++) {
    let base = (head * ${NCH}u + c) * ${PT_STRIDE}u;
    let weight = exp(partial[base] - peak);
    normalizer += weight * partial[base + 1u];
    output += weight * partial[base + 4u + dimension];
  }
  return output / normalizer;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  for (var i = lid.x; i < d.k; i += 64u) { xs[i] = combine(i); }
  workgroupBarrier();
  let m = wg.x * 64u + lid.x;
  if (m >= d.m) { return; }
  var acc = 0.0;
  let rowW = m * (d.k / 4u);
  for (var g = 0u; g < d.ng; g++) {
    let packed = mt[m * d.ng + g];
    let scale = bitcast<f32>(packed & 0xFFFF0000u);
    let bias = bitcast<f32>(packed << 16u);
    var qa = 0.0;
    var xa = 0.0;
    for (var t = 0u; t < 16u; t++) {
      let word = w8[rowW + g * 16u + t];
      let k0 = g * 64u + t * 4u;
      qa += f32(i32(word << 24u) >> 24u) * xs[k0]
          + f32(i32(word << 16u) >> 24u) * xs[k0 + 1u]
          + f32(i32(word << 8u) >> 24u) * xs[k0 + 2u]
          + f32(i32(word) >> 24u) * xs[k0 + 3u];
      xa += xs[k0] + xs[k0 + 1u] + xs[k0 + 2u] + xs[k0 + 3u];
    }
    acc += scale * qa + bias * xa;
  }
  y[m] = y[m] + acc;
}`;

const WG_ADVANCE = WG_FAST + `
@group(0) @binding(0) var<storage, read_write> st: S;
@compute @workgroup_size(1)
fn main() { st.pos += 1u; st.step += 1u; }
`;

const WG_SAMPLE = WG_FAST + `
@group(0) @binding(0) var<storage, read_write> st: S;
@group(0) @binding(1) var<uniform> pr: SP;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<storage, read> randoms: array<f32>;
@group(0) @binding(4) var<storage, read_write> ids: array<u32>;
var<workgroup> partial: array<f32, 256>;

fn allowed(id: u32, nextPosition: u32) -> bool {
  if (nextPosition == ${MAXT - 1}u) { return id == ${EOS}u; }
  if (nextPosition >= 1u && nextPosition < ${MAXT - 1}u && ((nextPosition - 1u) % ${FRAME_STRIDE}u) == 0u) {
    return id == ${FRAME_START}u;
  }
  return id < ${CODEBOOK}u;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let nextPosition = st.pos + 1u;
  for (var i = lid.x; i < ${VOCAB}u; i += 256u) {
    if (!allowed(i, nextPosition)) { logits[i] = -1e30; }
  }
  workgroupBarrier();
  var localMax = -1e30;
  for (var i = lid.x; i < ${VOCAB}u; i += 256u) { localMax = max(localMax, logits[i]); }
  partial[lid.x] = localMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) { partial[lid.x] = max(partial[lid.x], partial[lid.x + s]); }
    workgroupBarrier();
  }
  let peak = partial[0];
  var localSum = 0.0;
  let temperature = max(pr.temp, 0.001);
  for (var i = lid.x; i < ${VOCAB}u; i += 256u) {
    var probability = exp((logits[i] - peak) / temperature);
    if (probability < pr.minp) { probability = 0.0; }
    logits[i] = probability;
    localSum += probability;
  }
  partial[lid.x] = localSum;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    var id = ${EOS}u;
    if (pr.temp < 0.02) {
      var best = -1.0;
      for (var i = 0u; i < ${VOCAB}u; i++) {
        if (logits[i] > best) { best = logits[i]; id = i; }
      }
    } else {
      var draw = randoms[st.step] * partial[0];
      for (var i = 0u; i < ${VOCAB}u; i++) {
        draw -= logits[i];
        if (draw <= 0.0) { id = i; break; }
      }
    }
    ids[st.step + 1u] = id;
    st.pos += 1u;
    st.step += 1u;
  }
}`;

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = value + Math.imul(value ^ (value >>> 7), 61 | value) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

async function fetchWithProgress(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress?.({phase: "download", done: received, total});
  }
  const joined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { joined.set(chunk, offset); offset += chunk.byteLength; }
  return joined.buffer;
}

export class TinyWorldWebGPUEngine {
  constructor({onProgress = null, onLog = null} = {}) {
    this.onProgress = onProgress;
    this.onLog = onLog;
    this.device = null;
    this.adapter = null;
    this.f16KV = false;
    this.header = null;
    this.q = {};
    this.f32 = {};
    this.shapes = {};
    this.pipelines = {};
    this.layers = [];
    this.shared = {};
    this.fast = null;
    this.uniforms = {};
    this.ready = false;
  }

  log(message) { this.onLog?.(message); }
  progress(payload) { this.onProgress?.(payload); }

  async initialize(modelUrl) {
    if (!navigator.gpu) throw new Error("WebGPU is unavailable. Use a current Chrome or Edge browser over localhost/HTTPS.");
    this.progress({phase: "gpu", label: "Requesting WebGPU device"});
    this.adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
    if (!this.adapter) throw new Error("No WebGPU adapter was returned by the browser.");
    this.f16KV = this.adapter.features.has("shader-f16");
    this.device = await this.adapter.requestDevice({requiredFeatures: this.f16KV ? ["shader-f16"] : []});
    this.device.addEventListener("uncapturederror", event => this.log(`GPU error: ${event.error.message}`));
    this.device.lost.then(info => { if (info.reason !== "destroyed") this.log(`GPU device lost: ${info.message}`); });
    this.log(`WebGPU ready · ${this.f16KV ? "f16" : "f32"} KV cache`);

    const started = performance.now();
    const bundle = await fetchWithProgress(modelUrl, value => this.progress(value));
    this._loadBundle(bundle);
    this.progress({phase: "compile", label: "Compiling WebGPU kernels"});
    await this._initializeFastPath();
    this.ready = true;
    this.log(`Transformer ready in ${((performance.now() - started) / 1000).toFixed(1)}s`);
    this.progress({phase: "ready", label: "Transformer ready"});
    return {
      f16KV: this.f16KV,
      checkpointStep: this.header.checkpoint_step,
      tensorCount: Object.keys(this.header.tensors).length,
    };
  }

  _upload(source, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
    const bytes = source instanceof Uint8Array
      ? source
      : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
    const buffer = this.device.createBuffer({size: bytes.byteLength, usage});
    const chunkBytes = 8 * 1024 * 1024;
    for (let offset = 0; offset < bytes.byteLength; offset += chunkBytes) {
      const length = Math.min(chunkBytes, bytes.byteLength - offset);
      this.device.queue.writeBuffer(buffer, offset, bytes.buffer, bytes.byteOffset + offset, length);
    }
    return buffer;
  }

  _loadBundle(bundle) {
    const view = new DataView(bundle);
    const headerLength = Number(view.getBigUint64(0, true));
    this.header = JSON.parse(new TextDecoder().decode(new Uint8Array(bundle, 8, headerLength)));
    if (this.header.format !== "tinyworld-transformer-q8-v1") throw new Error("Unsupported transformer bundle format.");
    const config = this.header.config;
    const expected = [config.hidden_size, config.num_hidden_layers, config.vocab_size, config.intermediate_size];
    if (expected.join(",") !== [DIM, NL, VOCAB, FF].join(",")) {
      throw new Error(`Model shape mismatch: received ${expected.join("/")}`);
    }
    const dataStart = 8 + headerLength;
    let index = 0;
    const entries = Object.entries(this.header.tensors);
    for (const [name, tensor] of entries) {
      this.shapes[name] = tensor.shape;
      if (tensor.kind === "q8") {
        const weightBytes = new Uint8Array(bundle, dataStart + tensor.weights[0], tensor.weights[1]);
        const metadataBytes = new Uint8Array(bundle, dataStart + tensor.metadata[0], tensor.metadata[1]);
        this.q[name] = {
          w8: this._upload(weightBytes), mt: this._upload(metadataBytes),
          w8bytes: weightBytes, mtbytes: metadataBytes, groups: tensor.groups,
        };
      } else {
        const bytes = new Uint8Array(bundle, dataStart + tensor.data[0], tensor.data[1]);
        this.f32[name] = this._upload(bytes);
      }
      index += 1;
      if (index % 12 === 0 || index === entries.length) {
        this.progress({phase: "upload", done: index, total: entries.length});
      }
    }
    this.bundle = bundle;
  }

  _buffer(floats, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
    return this.device.createBuffer({size: floats * 4, usage});
  }

  _kvBuffer(elements) {
    return this.device.createBuffer({size: elements * (this.f16KV ? 2 : 4), usage: GPUBufferUsage.STORAGE});
  }

  _uniform(values) {
    const buffer = this.device.createBuffer({size: Math.max(16, values.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    this.device.queue.writeBuffer(buffer, 0, values);
    return buffer;
  }

  _pipeline(code, label) {
    return this.device.createComputePipeline({
      label,
      layout: "auto",
      compute: {module: this.device.createShaderModule({code, label: `${label} shader`}), entryPoint: "main"},
    });
  }

  _bind(pipeline, buffers, label) {
    return this.device.createBindGroup({
      label,
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({binding, resource: {buffer}})),
    });
  }

  _dimensionUniform(m, k) {
    const key = `${m}:${k}`;
    if (!this.uniforms[key]) this.uniforms[key] = this._uniform(new Uint32Array([m, k, k / GROUP_SIZE, 0]));
    return this.uniforms[key];
  }

  _concatQuantized(names) {
    const weightLength = names.reduce((sum, name) => sum + this.q[name].w8bytes.byteLength, 0);
    const metadataLength = names.reduce((sum, name) => sum + this.q[name].mtbytes.byteLength, 0);
    const weights = this.device.createBuffer({size: weightLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
    const metadata = this.device.createBuffer({size: metadataLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
    let weightOffset = 0;
    let metadataOffset = 0;
    for (const name of names) {
      const tensor = this.q[name];
      this.device.queue.writeBuffer(weights, weightOffset, tensor.w8bytes);
      this.device.queue.writeBuffer(metadata, metadataOffset, tensor.mtbytes);
      weightOffset += tensor.w8bytes.byteLength;
      metadataOffset += tensor.mtbytes.byteLength;
    }
    return {weights, metadata};
  }

  async _initializeFastPath() {
    this.device.pushErrorScope("validation");
    const p = this.pipelines = {
      gather: this._pipeline(WG_EMBED_GATHER_Q8, "q8 embedding gather"),
      mvqLn: this._pipeline(WG_MVQ_LN, "q8 matvec + RMSNorm"),
      mvqO: this._pipeline(WG_MVQ_O, "attention combine + q8 output"),
      mvqSiluAdd: this._pipeline(WG_MVQ_EPI(`(x[i] / (1.0 + exp(-x[i]))) * x[i + ${FF}u]`, true), "q8 SwiGLU down + residual"),
      qkRope: this._pipeline(makeQkNormRope(this.f16KV), "QK norm + RoPE + KV append"),
      attention: this._pipeline(makeAttention(this.f16KV), "split-K attention"),
      advance: this._pipeline(WG_ADVANCE, "teacher-force advance"),
      sample: this._pipeline(WG_SAMPLE, "grammar sampler"),
    };
    const pipelineError = await this.device.popErrorScope();
    if (pipelineError) throw new Error(`WebGPU shader compilation failed: ${pipelineError.message}`);

    const concatenated = [];
    const duplicateNames = [];
    for (let layer = 0; layer < NL; layer++) {
      const prefix = `model.layers.${layer}.`;
      const qkvNames = ["q", "k", "v"].map(name => `${prefix}self_attn.${name}_proj.weight`);
      const guNames = ["gate", "up"].map(name => `${prefix}mlp.${name}_proj.weight`);
      concatenated.push({qkv: this._concatQuantized(qkvNames), gu: this._concatQuantized(guNames)});
      duplicateNames.push(...qkvNames, ...guNames);
    }
    await this.device.queue.onSubmittedWorkDone();
    for (const name of duplicateNames) {
      this.q[name].w8.destroy();
      this.q[name].mt.destroy();
      this.q[name].w8bytes = null;
      this.q[name].mtbytes = null;
    }

    const state = this._buffer(2);
    const ids = this._buffer(CHAIN + 1);
    const randoms = this._buffer(CHAIN);
    const sampling = this._uniform(new Float32Array([0.8, 0.05, 0, 0]));
    const idsRead = this.device.createBuffer({size: (CHAIN + 1) * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const logitsRead = this.device.createBuffer({size: VOCAB * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const invFrequency = this._upload(new Float32Array(Array.from({length: HD / 2}, (_, index) => 1 / Math.pow(1_000_000, (2 * index) / HD))));
    const qkv = this._buffer(NH * HD + 2 * NKV * HD);
    const gu = this._buffer(2 * FF);
    const partial = this._buffer(NH * NCH * PT_STRIDE);
    this.shared = {
      x: this._buffer(DIM), q: this._buffer(NH * HD), logits: this._buffer(VOCAB),
      qkv, gu, partial,
    };

    this.layers = [];
    for (let layer = 0; layer < NL; layer++) {
      const prefix = `model.layers.${layer}.`;
      const kc = this._kvBuffer(MAXT * NKV * HD);
      const vc = this._kvBuffer(MAXT * NKV * HD);
      const joined = concatenated[layer];
      const layerBindings = {
        qkv: {
          pipeline: p.mvqLn,
          bind: this._bind(p.mvqLn, [this._dimensionUniform(1024, DIM), joined.qkv.weights, joined.qkv.metadata, this.f32[`${prefix}input_layernorm.weight`], this.shared.x, qkv], `layer ${layer} qkv`),
          groups: 16,
        },
        qkRope: this._bind(p.qkRope, [state, invFrequency, this.f32[`${prefix}self_attn.q_norm.weight`], this.f32[`${prefix}self_attn.k_norm.weight`], qkv, this.shared.q, kc, vc], `layer ${layer} qk rope`),
        attention: this._bind(p.attention, [state, this.shared.q, kc, vc, partial], `layer ${layer} attention`),
        output: {
          pipeline: p.mvqO,
          bind: this._bind(p.mvqO, [this._dimensionUniform(DIM, NH * HD), this.q[`${prefix}self_attn.o_proj.weight`].w8, this.q[`${prefix}self_attn.o_proj.weight`].mt, partial, this.shared.x, state], `layer ${layer} output`),
          groups: 8,
        },
        gu: {
          pipeline: p.mvqLn,
          bind: this._bind(p.mvqLn, [this._dimensionUniform(2 * FF, DIM), joined.gu.weights, joined.gu.metadata, this.f32[`${prefix}post_attention_layernorm.weight`], this.shared.x, gu], `layer ${layer} gate up`),
          groups: 48,
        },
        down: {
          pipeline: p.mvqSiluAdd,
          bind: this._bind(p.mvqSiluAdd, [this._dimensionUniform(DIM, FF), this.q[`${prefix}mlp.down_proj.weight`].w8, this.q[`${prefix}mlp.down_proj.weight`].mt, gu, this.shared.x], `layer ${layer} down`),
          groups: 8,
        },
        kc, vc,
      };
      this.layers.push(layerBindings);
    }

    const embed = this.q["model.embed_tokens.weight"];
    const head = this.q["lm_head.weight"];
    this.fast = {
      state, ids, randoms, sampling, idsRead, logitsRead,
      gather: this._bind(p.gather, [state, ids, embed.w8, embed.mt, this.shared.x], "embedding gather"),
      advance: this._bind(p.advance, [state], "advance"),
      head: {
        pipeline: p.mvqLn,
        bind: this._bind(p.mvqLn, [this._dimensionUniform(VOCAB, DIM), head.w8, head.mt, this.f32["model.norm.weight"], this.shared.x, this.shared.logits], "language model head"),
        groups: Math.ceil(VOCAB / 64),
      },
      sample: this._bind(p.sample, [state, sampling, this.shared.logits, randoms, ids], "sampler"),
    };

    for (const tensor of Object.values(this.q)) {
      tensor.w8bytes = null;
      tensor.mtbytes = null;
    }
    this.bundle = null;
  }

  _encodeToken(run, withLogits = true) {
    run(this.pipelines.gather, this.fast.gather, 2);
    for (const layer of this.layers) {
      run(layer.qkv.pipeline, layer.qkv.bind, layer.qkv.groups);
      run(this.pipelines.qkRope, layer.qkRope, NH + NKV + NKV);
      run(this.pipelines.attention, layer.attention, NH * NCH);
      run(layer.output.pipeline, layer.output.bind, layer.output.groups);
      run(layer.gu.pipeline, layer.gu.bind, layer.gu.groups);
      run(layer.down.pipeline, layer.down.bind, layer.down.groups);
    }
    if (withLogits) run(this.fast.head.pipeline, this.fast.head.bind, this.fast.head.groups);
  }

  async _forcedChain(startPosition, tokenIds, wantLogits = false) {
    const count = tokenIds.length;
    if (count < 1 || count > CHAIN) throw new Error(`Teacher-force chain must contain 1-${CHAIN} tokens.`);
    this.device.queue.writeBuffer(this.fast.state, 0, new Uint32Array([startPosition, 0]));
    this.device.queue.writeBuffer(this.fast.ids, 0, new Uint32Array(tokenIds));
    const encoder = this.device.createCommandEncoder();
    let pass = encoder.beginComputePass();
    const run = (pipeline, bindGroup, groups) => {
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(groups);
    };
    for (let token = 0; token < count; token++) {
      const finalLogits = wantLogits && token === count - 1;
      this._encodeToken(run, finalLogits);
      if (finalLogits) {
        pass.end();
        encoder.copyBufferToBuffer(this.shared.logits, 0, this.fast.logitsRead, 0, VOCAB * 4);
      } else {
        run(this.pipelines.advance, this.fast.advance, 1);
      }
    }
    if (!wantLogits) pass.end();
    this.device.queue.submit([encoder.finish()]);
    if (!wantLogits) return null;
    await this.fast.logitsRead.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.fast.logitsRead.getMappedRange().slice(0));
    this.fast.logitsRead.unmap();
    return logits;
  }

  async _sampleChain(startPosition, lastId, count, temperature, minP, random) {
    if (count < 1 || count > CHAIN) throw new Error(`Sample chain must contain 1-${CHAIN} tokens.`);
    this.device.queue.writeBuffer(this.fast.state, 0, new Uint32Array([startPosition, 0]));
    this.device.queue.writeBuffer(this.fast.ids, 0, new Uint32Array([lastId]));
    const randoms = new Float32Array(CHAIN);
    for (let index = 0; index < count; index++) randoms[index] = random();
    this.device.queue.writeBuffer(this.fast.randoms, 0, randoms);
    this.device.queue.writeBuffer(this.fast.sampling, 0, new Float32Array([temperature, minP, 0, 0]));
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const run = (pipeline, bindGroup, groups) => {
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(groups);
    };
    for (let token = 0; token < count; token++) {
      this._encodeToken(run, true);
      run(this.pipelines.sample, this.fast.sample, 1);
    }
    pass.end();
    encoder.copyBufferToBuffer(this.fast.ids, 0, this.fast.idsRead, 0, (count + 1) * 4);
    this.device.queue.submit([encoder.finish()]);
    await this.fast.idsRead.mapAsync(GPUMapMode.READ);
    const ids = new Uint32Array(this.fast.idsRead.getMappedRange().slice(0));
    this.fast.idsRead.unmap();
    return Array.from(ids.slice(1, count + 1));
  }

  async generate(promptTokens, {temperature = 0.8, minP = 0.05, seed = 1} = {}) {
    if (!this.ready) throw new Error("Load the transformer before sampling.");
    if (promptTokens.length < 2 || promptTokens[0] !== BOS) throw new Error("Prompt must begin with BOS.");
    if ((promptTokens.length - 1) % FRAME_STRIDE !== 0) throw new Error("Prompt must contain complete frames.");
    if (promptTokens.length >= MAXT) throw new Error("Prompt leaves no room for a continuation.");
    const tokens = Array.from(promptTokens);
    const prefillTokens = tokens.length - 1;
    const prefillStart = performance.now();
    for (let offset = 0; offset < prefillTokens; offset += CHAIN) {
      const segment = tokens.slice(offset, Math.min(prefillTokens, offset + CHAIN));
      await this._forcedChain(offset, segment, false);
      this.progress({phase: "prefill", done: offset + segment.length, total: prefillTokens});
    }
    const prefillSeconds = (performance.now() - prefillStart) / 1000;

    const random = mulberry32(Number(seed) || 1);
    let position = tokens.length - 1;
    let lastId = tokens[tokens.length - 1];
    const generationStart = performance.now();
    while (tokens.length < MAXT) {
      const count = Math.min(CHAIN, MAXT - tokens.length);
      const sampled = await this._sampleChain(position, lastId, count, Number(temperature), Number(minP), random);
      if (sampled.length !== count) {
        throw new Error(`GPU sampler returned ${sampled.length} tokens for a ${count}-token chain.`);
      }
      tokens.push(...sampled);
      position += count;
      lastId = sampled[sampled.length - 1];
      this.progress({phase: "generate", done: tokens.length - promptTokens.length, total: MAXT - promptTokens.length});
    }
    const generationSeconds = (performance.now() - generationStart) / 1000;
    this._validateDocument(tokens);
    return {
      tokens,
      frameCodes: this.extractFrameCodes(tokens),
      prefillSeconds,
      generationSeconds,
      tokensPerSecond: (MAXT - promptTokens.length) / generationSeconds,
    };
  }

  _validateDocument(tokens) {
    if (tokens.length !== MAXT || tokens[0] !== BOS || tokens[MAXT - 1] !== EOS) {
      throw new Error(
        `Generated document structure is invalid: length=${tokens.length}, first=${tokens[0]}, last=${tokens[tokens.length - 1]} ` +
        `(expected ${MAXT}, ${BOS}, ${EOS}).`
      );
    }
    for (let frame = 0; frame < FRAMES; frame++) {
      const start = 1 + frame * FRAME_STRIDE;
      if (tokens[start] !== FRAME_START) throw new Error(`Missing frame delimiter at frame ${frame}.`);
      for (let index = 1; index <= TOKENS_PER_FRAME; index++) {
        if (tokens[start + index] >= CODEBOOK) throw new Error(`Invalid FSQ code in frame ${frame}.`);
      }
    }
  }

  extractFrameCodes(tokens) {
    const frames = [];
    for (let frame = 0; frame < FRAMES; frame++) {
      const start = 2 + frame * FRAME_STRIDE;
      frames.push(tokens.slice(start, start + TOKENS_PER_FRAME));
    }
    return frames;
  }

  async parityCheck(parity) {
    if (!this.ready) throw new Error("Load the transformer before running parity.");
    const ids = parity.ids;
    for (let offset = 0; offset < ids.length - 1; offset += CHAIN) {
      const count = Math.min(CHAIN, ids.length - 1 - offset);
      await this._forcedChain(offset, ids.slice(offset, offset + count), false);
    }
    const logits = await this._forcedChain(ids.length - 1, [ids[ids.length - 1]], true);
    const ranked = Array.from(logits, (value, id) => ({id, value})).sort((a, b) => b.value - a.value);
    const top16 = new Set(ranked.slice(0, 16).map(item => item.id));
    const overlap = parity.top_ids.slice(0, 16).filter(id => top16.has(id)).length;
    const deltas = parity.top_ids.map((id, index) => Math.abs(logits[id] - parity.top_logits[index]));
    return {
      referenceTopId: parity.top_ids[0],
      webgpuTopId: ranked[0].id,
      top16Overlap: overlap,
      maxReferenceTopLogitDelta: Math.max(...deltas),
    };
  }
}

export const TOKENS = {BOS, EOS, FRAME_START, CODEBOOK, MAXT, FRAMES, TOKENS_PER_FRAME, FRAME_STRIDE};
