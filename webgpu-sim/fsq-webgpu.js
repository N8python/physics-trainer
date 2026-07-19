// Handrolled WebGPU implementation of the trained Tiny World FSQ codec.
// Implements Conv2d, GroupNorm+SiLU, residual blocks, average pooling,
// nearest-neighbor upsample+Conv2d, and finite scalar quantization directly.

const WORKGROUP = 256;
const IMAGE_SIZE = 256;
const LATENT_SIZE = 8;
const LATENT_CHANNELS = 6;
const TOKENS_PER_FRAME = 64;
const CODEBOOK_SIZE = 15625;

const WG_CONV = `
struct P {
  inC: u32, outC: u32, inH: u32, inW: u32,
  outH: u32, outW: u32, kernel: u32, pad: u32,
  upsample: u32, addResidual: u32, hasBias: u32, batch: u32,
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let plane = p.outH * p.outW;
  let perBatch = p.outC * plane;
  let total = p.batch * perBatch;
  let linear = gid.x;
  if (linear >= total) { return; }
  let b = linear / perBatch;
  let withinBatch = linear % perBatch;
  let oc = withinBatch / plane;
  let spatial = withinBatch % plane;
  let oy = spatial / p.outW;
  let ox = spatial % p.outW;
  var sum = 0.0;
  if (p.hasBias != 0u) { sum = bias[oc]; }
  for (var ic = 0u; ic < p.inC; ic++) {
    for (var ky = 0u; ky < p.kernel; ky++) {
      let sourceY = i32(oy) + i32(ky) - i32(p.pad);
      let sourceLimitY = select(p.inH, p.inH * 2u, p.upsample != 0u);
      if (sourceY < 0 || sourceY >= i32(sourceLimitY)) { continue; }
      let iy = select(u32(sourceY), u32(sourceY) / 2u, p.upsample != 0u);
      for (var kx = 0u; kx < p.kernel; kx++) {
        let sourceX = i32(ox) + i32(kx) - i32(p.pad);
        let sourceLimitX = select(p.inW, p.inW * 2u, p.upsample != 0u);
        if (sourceX < 0 || sourceX >= i32(sourceLimitX)) { continue; }
        let ix = select(u32(sourceX), u32(sourceX) / 2u, p.upsample != 0u);
        let inputIndex = ((b * p.inC + ic) * p.inH + iy) * p.inW + ix;
        let weightIndex = (((oc * p.inC + ic) * p.kernel + ky) * p.kernel + kx);
        sum += input[inputIndex] * weight[weightIndex];
      }
    }
  }
  if (p.addResidual != 0u) { sum += residual[linear]; }
  output[linear] = sum;
}`;

const WG_GROUP_NORM_SILU = `
struct P {
  channels: u32, height: u32, width: u32, groups: u32,
  batch: u32, applySilu: u32, pad0: u32, pad1: u32,
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
var<workgroup> sums: array<f32, ${WORKGROUP}>;
var<workgroup> squares: array<f32, ${WORKGROUP}>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let group = wg.x % p.groups;
  let b = wg.x / p.groups;
  let groupChannels = p.channels / p.groups;
  let plane = p.height * p.width;
  let count = groupChannels * plane;
  var localSum = 0.0;
  var localSquare = 0.0;
  for (var i = lid.x; i < count; i += ${WORKGROUP}u) {
    let localChannel = i / plane;
    let spatial = i % plane;
    let channel = group * groupChannels + localChannel;
    let index = (b * p.channels + channel) * plane + spatial;
    let value = input[index];
    localSum += value;
    localSquare += value * value;
  }
  sums[lid.x] = localSum;
  squares[lid.x] = localSquare;
  workgroupBarrier();
  for (var stride = ${WORKGROUP / 2}u; stride > 0u; stride >>= 1u) {
    if (lid.x < stride) {
      sums[lid.x] += sums[lid.x + stride];
      squares[lid.x] += squares[lid.x + stride];
    }
    workgroupBarrier();
  }
  let mean = sums[0] / f32(count);
  let variance = max(squares[0] / f32(count) - mean * mean, 0.0);
  let inverseStd = inverseSqrt(variance + 1e-6);
  for (var i = lid.x; i < count; i += ${WORKGROUP}u) {
    let localChannel = i / plane;
    let spatial = i % plane;
    let channel = group * groupChannels + localChannel;
    let index = (b * p.channels + channel) * plane + spatial;
    var value = (input[index] - mean) * inverseStd * weight[channel] + bias[channel];
    if (p.applySilu != 0u) { value = value / (1.0 + exp(-value)); }
    output[index] = value;
  }
}`;

const WG_AVG_POOL = `
struct P { channels: u32, inH: u32, inW: u32, batch: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let outH = p.inH / 2u;
  let outW = p.inW / 2u;
  let plane = outH * outW;
  let perBatch = p.channels * plane;
  let linear = gid.x;
  if (linear >= p.batch * perBatch) { return; }
  let b = linear / perBatch;
  let withinBatch = linear % perBatch;
  let channel = withinBatch / plane;
  let spatial = withinBatch % plane;
  let oy = spatial / outW;
  let ox = spatial % outW;
  let base = ((b * p.channels + channel) * p.inH + oy * 2u) * p.inW + ox * 2u;
  output[linear] = 0.25 * (input[base] + input[base + 1u] + input[base + p.inW] + input[base + p.inW + 1u]);
}`;

const WG_DEQUANTIZE = `
@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read_write> latents: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let linear = gid.x;
  let b = linear / ${TOKENS_PER_FRAME}u;
  let spatial = linear % ${TOKENS_PER_FRAME}u;
  let code = codes[linear];
  let basis = array<u32, 6>(1u, 5u, 25u, 125u, 625u, 3125u);
  for (var channel = 0u; channel < ${LATENT_CHANNELS}u; channel++) {
    let digit = (code / basis[channel]) % 5u;
    latents[(b * ${LATENT_CHANNELS}u + channel) * ${TOKENS_PER_FRAME}u + spatial] = (f32(digit) - 2.0) / 2.0;
  }
}`;

const WG_QUANTIZE = `
@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read_write> codes: array<u32>;
@group(0) @binding(2) var<storage, read_write> latents: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let linear = gid.x;
  let b = linear / ${TOKENS_PER_FRAME}u;
  let spatial = linear % ${TOKENS_PER_FRAME}u;
  let basis = array<u32, 6>(1u, 5u, 25u, 125u, 625u, 3125u);
  var index = 0u;
  for (var channel = 0u; channel < ${LATENT_CHANNELS}u; channel++) {
    let offset = (b * ${LATENT_CHANNELS}u + channel) * ${TOKENS_PER_FRAME}u + spatial;
    let rounded = round(tanh(raw[offset]) * 1.998);
    let quantized = rounded / 2.0;
    latents[offset] = quantized;
    index += u32(i32(rounded) + 2) * basis[channel];
  }
  codes[linear] = index;
}`;

function groupsFor(channels) {
  for (const groups of [32, 16, 8, 4, 2, 1]) if (channels % groups === 0) return groups;
  return 1;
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
    onProgress?.({phase: "codec-download", done: received, total});
  }
  const joined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { joined.set(chunk, offset); offset += chunk.byteLength; }
  return joined.buffer;
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exponent = Math.exp(value);
  return exponent / (1 + exponent);
}

export class FSQWebGPUCodec {
  constructor({maxBatchSize = 2, onProgress = null, onLog = null} = {}) {
    this.maxBatchSize = maxBatchSize;
    this.onProgress = onProgress;
    this.onLog = onLog;
    this.device = null;
    this.header = null;
    this.weights = null;
    this.zero = null;
    this.activations = [];
    this.pipelines = {};
    this.uniforms = new Map();
    this.plans = new Map();
    this.ready = false;
  }

  log(message) { this.onLog?.(message); }

  async initialize(url, {device = null} = {}) {
    if (!navigator.gpu && !device) throw new Error("WebGPU is required for the handrolled FSQ codec.");
    this.device = device;
    if (!this.device) {
      const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
      if (!adapter) throw new Error("No WebGPU adapter is available for the FSQ codec.");
      this.device = await adapter.requestDevice();
    }
    const started = performance.now();
    const bundle = await fetchWithProgress(url, this.onProgress);
    this._loadBundle(bundle);
    this.onProgress?.({phase: "codec-compile", label: "Compiling handrolled FSQ kernels"});
    this.device.pushErrorScope("validation");
    this.pipelines = {
      conv: this._pipeline(WG_CONV, "FSQ Conv2d"),
      norm: this._pipeline(WG_GROUP_NORM_SILU, "FSQ GroupNorm + SiLU"),
      pool: this._pipeline(WG_AVG_POOL, "FSQ average pool"),
      dequantize: this._pipeline(WG_DEQUANTIZE, "FSQ indices to codes"),
      quantize: this._pipeline(WG_QUANTIZE, "FSQ codes to indices"),
    };
    const error = await this.device.popErrorScope();
    if (error) throw new Error(`FSQ WebGPU shader compilation failed: ${error.message}`);
    this._allocateBuffers();
    this.ready = true;
    this.log(`Handrolled FSQ WebGPU codec ready in ${((performance.now() - started) / 1000).toFixed(2)}s · ${this.header.parameter_count.toLocaleString()} parameters`);
    return {provider: "HANDROLLED WEBGPU", parameterCount: this.header.parameter_count};
  }

  _loadBundle(bundle) {
    const view = new DataView(bundle);
    const headerLength = Number(view.getBigUint64(0, true));
    this.header = JSON.parse(new TextDecoder().decode(new Uint8Array(bundle, 8, headerLength)));
    if (this.header.format !== "tinyworld-fsq-codec-f32-v1") throw new Error("Unsupported FSQ codec bundle.");
    const payload = new Uint8Array(bundle, 8 + headerLength);
    this.weights = this.device.createBuffer({size: payload.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
    const chunkBytes = 8 * 1024 * 1024;
    for (let offset = 0; offset < payload.byteLength; offset += chunkBytes) {
      const length = Math.min(chunkBytes, payload.byteLength - offset);
      this.device.queue.writeBuffer(this.weights, offset, payload.buffer, payload.byteOffset + offset, length);
    }
  }

  _allocateBuffers() {
    const maximumElements = this.maxBatchSize * 32 * IMAGE_SIZE * IMAGE_SIZE;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.activations = Array.from({length: 3}, (_, index) => this.device.createBuffer({label: `FSQ activation ${index}`, size: maximumElements * 4, usage}));
    this.zero = this.device.createBuffer({size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
    this.codes = this.device.createBuffer({size: this.maxBatchSize * TOKENS_PER_FRAME * 4, usage});
    this.indicesRead = this.device.createBuffer({size: this.maxBatchSize * TOKENS_PER_FRAME * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    this.rgbRead = this.device.createBuffer({size: this.maxBatchSize * 3 * IMAGE_SIZE * IMAGE_SIZE * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
  }

  _pipeline(code, label) {
    return this.device.createComputePipeline({label, layout: "auto", compute: {module: this.device.createShaderModule({code, label: `${label} shader`}), entryPoint: "main"}});
  }

  _uniform(values) {
    const key = Array.from(values).join(":");
    if (this.uniforms.has(key)) return this.uniforms.get(key);
    const buffer = this.device.createBuffer({size: Math.max(16, values.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    this.device.queue.writeBuffer(buffer, 0, values);
    this.uniforms.set(key, buffer);
    return buffer;
  }

  _weight(name) {
    const tensor = this.header.tensors[name];
    if (!tensor) throw new Error(`FSQ bundle is missing ${name}`);
    return {buffer: this.weights, offset: tensor.offset, size: tensor.bytes};
  }

  _buffer(id) { return {buffer: this.activations[id]}; }

  _bind(pipeline, resources, label) {
    return this.device.createBindGroup({
      label,
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({binding, resource: resource?.buffer ? resource : {buffer: resource}})),
    });
  }

  _pick(excluded) {
    for (let id = 0; id < this.activations.length; id++) if (!excluded.has(id)) return id;
    throw new Error("FSQ activation planner exhausted its buffer pool.");
  }

  _addNorm(ops, input, output, prefix, channels, height, width, batch) {
    const groups = groupsFor(channels);
    const params = this._uniform(new Uint32Array([channels, height, width, groups, batch, 1, 0, 0]));
    ops.push({
      pipeline: this.pipelines.norm,
      bind: this._bind(this.pipelines.norm, [params, this._buffer(input), this._weight(`${prefix}.weight`), this._weight(`${prefix}.bias`), this._buffer(output)], `${prefix} norm`),
      groups: batch * groups,
    });
  }

  _addConv(ops, input, output, weightName, {inC, outC, inH, inW, kernel, pad, batch, biasName = null, upsample = false, residual = null}) {
    const outH = upsample ? inH * 2 : inH;
    const outW = upsample ? inW * 2 : inW;
    const params = this._uniform(new Uint32Array([inC, outC, inH, inW, outH, outW, kernel, pad, upsample ? 1 : 0, residual === null ? 0 : 1, biasName ? 1 : 0, batch]));
    const bias = biasName ? this._weight(biasName) : {buffer: this.zero};
    const residualBuffer = residual === null ? {buffer: this.zero} : this._buffer(residual);
    const total = batch * outC * outH * outW;
    ops.push({
      pipeline: this.pipelines.conv,
      bind: this._bind(this.pipelines.conv, [params, this._buffer(input), this._weight(weightName), bias, residualBuffer, this._buffer(output)], `${weightName} conv`),
      groups: Math.ceil(total / WORKGROUP),
    });
    return {buffer: output, channels: outC, height: outH, width: outW};
  }

  _addPool(ops, state, output, batch) {
    const params = this._uniform(new Uint32Array([state.channels, state.height, state.width, batch]));
    const total = batch * state.channels * (state.height / 2) * (state.width / 2);
    ops.push({
      pipeline: this.pipelines.pool,
      bind: this._bind(this.pipelines.pool, [params, this._buffer(state.buffer), this._buffer(output)], "average pool"),
      groups: Math.ceil(total / WORKGROUP),
    });
    return {buffer: output, channels: state.channels, height: state.height / 2, width: state.width / 2};
  }

  _addResBlock(ops, state, prefix, outChannels, batch) {
    const input = state.buffer;
    const norm1 = this._pick(new Set([input]));
    const conv1 = this._pick(new Set([input, norm1]));
    this._addNorm(ops, input, norm1, `${prefix}.norm1`, state.channels, state.height, state.width, batch);
    this._addConv(ops, norm1, conv1, `${prefix}.conv1.weight`, {inC: state.channels, outC: outChannels, inH: state.height, inW: state.width, kernel: 3, pad: 1, batch});
    this._addNorm(ops, conv1, norm1, `${prefix}.norm2`, outChannels, state.height, state.width, batch);
    let residual = input;
    let output = conv1;
    if (state.channels !== outChannels) {
      residual = conv1;
      this._addConv(ops, input, residual, `${prefix}.shortcut.weight`, {inC: state.channels, outC: outChannels, inH: state.height, inW: state.width, kernel: 1, pad: 0, batch});
      output = input;
    }
    return this._addConv(ops, norm1, output, `${prefix}.conv2.weight`, {inC: outChannels, outC: outChannels, inH: state.height, inW: state.width, kernel: 3, pad: 1, batch, residual});
  }

  _buildEncoderPlan(batch) {
    const ops = [];
    const config = this.header.config;
    const downsampleCount = Math.log2(config.image_size / config.latent_size);
    let state = this._addConv(ops, 0, 1, "encoder.conv_in.weight", {inC: 3, outC: config.base_channels, inH: IMAGE_SIZE, inW: IMAGE_SIZE, kernel: 3, pad: 1, batch});
    for (let level = 0; level < config.channel_multipliers.length; level++) {
      const outChannels = config.base_channels * config.channel_multipliers[level];
      for (let block = 0; block < config.num_res_blocks; block++) state = this._addResBlock(ops, state, `encoder.levels.${level}.blocks.${block}`, outChannels, batch);
      if (level < downsampleCount) state = this._addPool(ops, state, this._pick(new Set([state.buffer])), batch);
    }
    for (let block = 0; block < config.num_res_blocks; block++) state = this._addResBlock(ops, state, `encoder.mid.${block}`, state.channels, batch);
    const normalized = this._pick(new Set([state.buffer]));
    this._addNorm(ops, state.buffer, normalized, "encoder.norm_out", state.channels, state.height, state.width, batch);
    const output = this._pick(new Set([normalized]));
    state = this._addConv(ops, normalized, output, "encoder.conv_out.weight", {inC: state.channels, outC: LATENT_CHANNELS, inH: state.height, inW: state.width, kernel: 1, pad: 0, batch, biasName: "encoder.conv_out.bias"});
    return {ops, final: state};
  }

  _buildDecoderPlan(batch) {
    const ops = [];
    const config = this.header.config;
    const downsampleCount = Math.log2(config.image_size / config.latent_size);
    let state = this._addConv(ops, 0, 1, "decoder.conv_in.weight", {inC: LATENT_CHANNELS, outC: config.base_channels * config.channel_multipliers.at(-1), inH: LATENT_SIZE, inW: LATENT_SIZE, kernel: 3, pad: 1, batch, biasName: "decoder.conv_in.bias"});
    for (let block = 0; block < config.num_res_blocks; block++) state = this._addResBlock(ops, state, `decoder.mid.${block}`, state.channels, batch);
    for (let module = 0; module < config.channel_multipliers.length; module++) {
      const originalLevel = config.channel_multipliers.length - 1 - module;
      const outChannels = config.base_channels * config.channel_multipliers[originalLevel];
      for (let block = 0; block < config.num_res_blocks; block++) state = this._addResBlock(ops, state, `decoder.levels.${module}.blocks.${block}`, outChannels, batch);
      if (originalLevel > 0) {
        const output = this._pick(new Set([state.buffer]));
        const scale = originalLevel <= downsampleCount;
        state = this._addConv(ops, state.buffer, output, `decoder.levels.${module}.upsample.conv.weight`, {inC: state.channels, outC: state.channels, inH: state.height, inW: state.width, kernel: 3, pad: 1, batch, biasName: `decoder.levels.${module}.upsample.conv.bias`, upsample: scale});
      }
    }
    const normalized = this._pick(new Set([state.buffer]));
    this._addNorm(ops, state.buffer, normalized, "decoder.norm_out", state.channels, state.height, state.width, batch);
    const output = this._pick(new Set([normalized]));
    state = this._addConv(ops, normalized, output, "decoder.conv_out.weight", {inC: state.channels, outC: 3, inH: state.height, inW: state.width, kernel: 3, pad: 1, batch, biasName: "decoder.conv_out.bias"});
    return {ops, final: state};
  }

  _plan(kind, batch) {
    const key = `${kind}:${batch}`;
    if (!this.plans.has(key)) this.plans.set(key, kind === "encoder" ? this._buildEncoderPlan(batch) : this._buildDecoderPlan(batch));
    return this.plans.get(key);
  }

  _dispatchPlan(pass, plan) {
    for (const operation of plan.ops) {
      pass.setPipeline(operation.pipeline);
      pass.setBindGroup(0, operation.bind);
      pass.dispatchWorkgroups(operation.groups);
    }
  }

  async encodeNCHW(images, batch = 1) {
    if (!this.ready) throw new Error("Initialize the FSQ WebGPU codec first.");
    if (batch < 1 || batch > this.maxBatchSize) throw new Error(`Encoder batch must be 1-${this.maxBatchSize}.`);
    if (images.length !== batch * 3 * IMAGE_SIZE * IMAGE_SIZE) throw new Error("Encoder input must be float32 NCHW 256×256 RGB.");
    const plan = this._plan("encoder", batch);
    this.device.queue.writeBuffer(this.activations[0], 0, images);
    const quantized = this._pick(new Set([plan.final.buffer]));
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this._dispatchPlan(pass, plan);
    const quantBind = this._bind(this.pipelines.quantize, [this._buffer(plan.final.buffer), this.codes, this._buffer(quantized)], "FSQ quantize");
    pass.setPipeline(this.pipelines.quantize);
    pass.setBindGroup(0, quantBind);
    pass.dispatchWorkgroups(batch);
    pass.end();
    encoder.copyBufferToBuffer(this.codes, 0, this.indicesRead, 0, batch * TOKENS_PER_FRAME * 4);
    const started = performance.now();
    this.device.queue.submit([encoder.finish()]);
    await this.indicesRead.mapAsync(GPUMapMode.READ);
    const indices = new Uint32Array(this.indicesRead.getMappedRange().slice(0, batch * TOKENS_PER_FRAME * 4));
    this.indicesRead.unmap();
    return {indices, seconds: (performance.now() - started) / 1000};
  }

  async _decodeBatch(frames) {
    const batch = frames.length;
    const flattened = new Uint32Array(batch * TOKENS_PER_FRAME);
    for (let index = 0; index < batch; index++) {
      if (frames[index].length !== TOKENS_PER_FRAME) throw new Error(`Frame ${index} has ${frames[index].length} codes; expected ${TOKENS_PER_FRAME}.`);
      for (const code of frames[index]) {
        if (!Number.isInteger(code) || code < 0 || code >= CODEBOOK_SIZE) throw new Error(`Invalid FSQ code ${code} in frame ${index}.`);
      }
      flattened.set(frames[index], index * TOKENS_PER_FRAME);
    }
    this.device.queue.writeBuffer(this.codes, 0, flattened);
    const plan = this._plan("decoder", batch);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const dequantBind = this._bind(this.pipelines.dequantize, [this.codes, this._buffer(0)], "FSQ dequantize");
    pass.setPipeline(this.pipelines.dequantize);
    pass.setBindGroup(0, dequantBind);
    pass.dispatchWorkgroups(batch);
    this._dispatchPlan(pass, plan);
    pass.end();
    const values = batch * 3 * IMAGE_SIZE * IMAGE_SIZE;
    encoder.copyBufferToBuffer(this.activations[plan.final.buffer], 0, this.rgbRead, 0, values * 4);
    this.device.queue.submit([encoder.finish()]);
    await this.rgbRead.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.rgbRead.getMappedRange().slice(0, values * 4));
    this.rgbRead.unmap();
    return logits;
  }

  async decode(frameCodes, {batchSize = this.maxBatchSize} = {}) {
    if (!this.ready) throw new Error("Initialize the FSQ WebGPU codec first.");
    const effectiveBatch = Math.max(1, Math.min(this.maxBatchSize, batchSize));
    const bitmaps = [];
    const started = performance.now();
    for (let offset = 0; offset < frameCodes.length; offset += effectiveBatch) {
      const frames = frameCodes.slice(offset, offset + effectiveBatch);
      const logits = await this._decodeBatch(frames);
      const plane = IMAGE_SIZE * IMAGE_SIZE;
      for (let b = 0; b < frames.length; b++) {
        const pixels = new Uint8ClampedArray(plane * 4);
        const batchOffset = b * 3 * plane;
        for (let pixel = 0; pixel < plane; pixel++) {
          pixels[pixel * 4] = Math.round(255 * sigmoid(logits[batchOffset + pixel]));
          pixels[pixel * 4 + 1] = Math.round(255 * sigmoid(logits[batchOffset + plane + pixel]));
          pixels[pixel * 4 + 2] = Math.round(255 * sigmoid(logits[batchOffset + 2 * plane + pixel]));
          pixels[pixel * 4 + 3] = 255;
        }
        bitmaps.push(await createImageBitmap(new ImageData(pixels, IMAGE_SIZE, IMAGE_SIZE)));
      }
      this.onProgress?.({phase: "decode", done: bitmaps.length, total: frameCodes.length});
    }
    return {bitmaps, seconds: (performance.now() - started) / 1000};
  }

  async parityCheck({metadataUrl, inputUrl, expectedLogitsUrl}) {
    const [metadata, imageBlob, logitsBuffer] = await Promise.all([
      fetch(metadataUrl).then(response => response.json()),
      fetch(inputUrl).then(response => response.blob()),
      fetch(expectedLogitsUrl).then(response => response.arrayBuffer()),
    ]);
    const bitmap = await createImageBitmap(imageBlob);
    const canvas = new OffscreenCanvas(IMAGE_SIZE, IMAGE_SIZE);
    const context = canvas.getContext("2d", {willReadFrequently: true});
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const image = FSQWebGPUCodec.imageDataToNCHW(context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE));
    const encoded = await this.encodeNCHW(image);
    const expectedCodes = Uint32Array.from(metadata.codes);
    let codeMatches = 0;
    for (let index = 0; index < TOKENS_PER_FRAME; index++) {
      if (encoded.indices[index] === expectedCodes[index]) codeMatches++;
    }
    const actualLogits = await this._decodeBatch([expectedCodes]);
    const expectedLogits = new Float32Array(logitsBuffer);
    if (actualLogits.length !== expectedLogits.length) throw new Error("FSQ decoder parity fixture has the wrong shape.");
    let maximumAbsoluteError = 0;
    let absoluteError = 0;
    for (let index = 0; index < actualLogits.length; index++) {
      const difference = Math.abs(actualLogits[index] - expectedLogits[index]);
      maximumAbsoluteError = Math.max(maximumAbsoluteError, difference);
      absoluteError += difference;
    }
    return {
      codeMatches,
      codeCount: TOKENS_PER_FRAME,
      decoderMaximumAbsoluteError: maximumAbsoluteError,
      decoderMeanAbsoluteError: absoluteError / actualLogits.length,
    };
  }

  static imageDataToNCHW(imageData) {
    if (imageData.width !== IMAGE_SIZE || imageData.height !== IMAGE_SIZE) throw new Error("Encoder ImageData must be 256×256.");
    const plane = IMAGE_SIZE * IMAGE_SIZE;
    const output = new Float32Array(3 * plane);
    for (let pixel = 0; pixel < plane; pixel++) {
      output[pixel] = imageData.data[pixel * 4] / 255;
      output[plane + pixel] = imageData.data[pixel * 4 + 1] / 255;
      output[2 * plane + pixel] = imageData.data[pixel * 4 + 2] / 255;
    }
    return output;
  }
}

export const FSQ_CODEC_CONSTANTS = {IMAGE_SIZE, LATENT_SIZE, LATENT_CHANNELS, TOKENS_PER_FRAME, CODEBOOK_SIZE};
