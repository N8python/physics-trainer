import * as ort from "./vendor/onnxruntime/ort.webgpu.bundle.min.mjs";

const IMAGE_SIZE = 256;
const LATENT_SIZE = 8;
const CHANNELS = 6;
const LEVELS = 5;
const BASIS = [1, 5, 25, 125, 625, 3125];

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exponent = Math.exp(value);
  return exponent / (1 + exponent);
}

async function fetchBytes(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress?.({phase: "decoder-download", done: received, total});
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return bytes;
}

export class FSQDecoder {
  constructor({onProgress = null, onLog = null} = {}) {
    this.onProgress = onProgress;
    this.onLog = onLog;
    this.session = null;
    this.provider = null;
  }

  async initialize(modelUrl) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = "error";
    const bytes = await fetchBytes(modelUrl, this.onProgress);
    this.onProgress?.({phase: "decoder-compile", label: "Compiling FSQ decoder"});
    // ORT WebGPU 1.27 corrupts this decoder's Conv/InstanceNorm/Resize graph on
    // current Chrome. WASM matches PyTorch to numerical precision; the causal
    // transformer remains a raw WebGPU implementation.
    const providers = ["wasm"];
    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: providers,
      graphOptimizationLevel: "all",
      preferredOutputLocation: "cpu",
    });
    this.provider = "WASM (verified against PyTorch)";
    this.onLog?.(`FSQ decoder ready · ${this.provider}`);
    return {provider: this.provider};
  }

  _codesToLatents(frames) {
    const batch = frames.length;
    const latents = new Float32Array(batch * CHANNELS * LATENT_SIZE * LATENT_SIZE);
    const plane = LATENT_SIZE * LATENT_SIZE;
    for (let b = 0; b < batch; b++) {
      if (frames[b].length !== plane) throw new Error(`Frame ${b} has ${frames[b].length} codes; expected ${plane}.`);
      for (let spatial = 0; spatial < plane; spatial++) {
        const code = frames[b][spatial];
        if (!Number.isInteger(code) || code < 0 || code >= LEVELS ** CHANNELS) {
          throw new Error(`Invalid FSQ code ${code} in frame ${b}.`);
        }
        for (let channel = 0; channel < CHANNELS; channel++) {
          const digit = Math.floor(code / BASIS[channel]) % LEVELS;
          latents[(b * CHANNELS + channel) * plane + spatial] = (digit - 2) / 2;
        }
      }
    }
    return latents;
  }

  _logitsToBitmap(logits, batchIndex) {
    const plane = IMAGE_SIZE * IMAGE_SIZE;
    const batchOffset = batchIndex * 3 * plane;
    const pixels = new Uint8ClampedArray(plane * 4);
    for (let pixel = 0; pixel < plane; pixel++) {
      pixels[pixel * 4] = Math.round(255 * sigmoid(logits[batchOffset + pixel]));
      pixels[pixel * 4 + 1] = Math.round(255 * sigmoid(logits[batchOffset + plane + pixel]));
      pixels[pixel * 4 + 2] = Math.round(255 * sigmoid(logits[batchOffset + 2 * plane + pixel]));
      pixels[pixel * 4 + 3] = 255;
    }
    return createImageBitmap(new ImageData(pixels, IMAGE_SIZE, IMAGE_SIZE));
  }

  async decode(frameCodes, {batchSize = 4} = {}) {
    if (!this.session) throw new Error("Load the FSQ decoder before decoding frames.");
    const bitmaps = [];
    const started = performance.now();
    for (let offset = 0; offset < frameCodes.length; offset += batchSize) {
      const frames = frameCodes.slice(offset, offset + batchSize);
      const latents = this._codesToLatents(frames);
      const input = new ort.Tensor("float32", latents, [frames.length, CHANNELS, LATENT_SIZE, LATENT_SIZE]);
      const result = await this.session.run({latents: input});
      const output = result.logits;
      const logits = output.location === "cpu" ? output.data : await output.getData();
      for (let index = 0; index < frames.length; index++) {
        bitmaps.push(await this._logitsToBitmap(logits, index));
      }
      output.dispose();
      this.onProgress?.({phase: "decode", done: bitmaps.length, total: frameCodes.length});
    }
    return {bitmaps, seconds: (performance.now() - started) / 1000};
  }
}

// ONNX/WASM encoder retained only for reproducible performance comparison.
// The application itself imports FSQWebGPUCodec and never loads this module.
export class FSQEncoderBaseline {
  constructor({onProgress = null} = {}) {
    this.onProgress = onProgress;
    this.session = null;
  }

  async initialize(modelUrl) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = "error";
    const bytes = await fetchBytes(modelUrl, this.onProgress);
    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      preferredOutputLocation: "cpu",
    });
  }

  async encodeNCHW(images, batch = 1) {
    if (!this.session) throw new Error("Load the FSQ encoder baseline before encoding frames.");
    if (images.length !== batch * 3 * IMAGE_SIZE * IMAGE_SIZE) throw new Error("Encoder input must be float32 NCHW 256×256 RGB.");
    const started = performance.now();
    const input = new ort.Tensor("float32", images, [batch, 3, IMAGE_SIZE, IMAGE_SIZE]);
    const result = await this.session.run({images: input});
    const output = result.indices;
    const values = output.location === "cpu" ? output.data : await output.getData();
    const indices = Uint32Array.from(values, Number);
    output.dispose();
    return {indices, seconds: (performance.now() - started) / 1000};
  }
}
