#!/usr/bin/env node
// Reproducible browser benchmark for the handrolled WebGPU FSQ codec.

import {chromium} from "playwright";

const baseUrl = process.argv[2] || "http://127.0.0.1:8765";
const repeats = 3;
let browser;
const hardTimeout = setTimeout(() => {
  console.error("Codec benchmark exceeded its 120-second hard timeout.");
  process.exit(124);
}, 120_000);

try {
  console.error(`Opening ${baseUrl} in headless Chromium...`);
  browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
  });
  const page = await browser.newPage();
  page.on("console", message => {
    if (message.text().startsWith("BENCH ")) console.error(message.text());
  });
  await page.goto(baseUrl, {waitUntil: "domcontentloaded", timeout: 10_000});
  console.error("Loading handrolled WebGPU and verified WASM codec weights...");
  const result = await page.evaluate(async ({repeats}) => {
    const [{FSQWebGPUCodec}, {FSQDecoder, FSQEncoderBaseline}] = await Promise.all([
      import("/fsq-webgpu.js"),
      import("/fsq-decoder.js"),
    ]);
    const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
    if (!adapter) throw new Error("No WebGPU adapter is available.");
    const device = await adapter.requestDevice();
    const webgpu = new FSQWebGPUCodec({maxBatchSize: 2});
    const wasm = new FSQDecoder();
    const wasmEncoder = new FSQEncoderBaseline();
    await webgpu.initialize("/model/fsq-codec-f32.bin", {device});
    await wasm.initialize("/model/fsq-decoder.onnx");
    await wasmEncoder.initialize("/model/fsq-encoder.onnx");

    const promptBank = await fetch("/model/prompts.json").then(response => response.json());
    const flatCodes = promptBank.prompts.find(prompt => prompt.id === "balls-3-sample-0").frame_codes;
    const promptFrames = Array.from({length: 32}, (_, index) => flatCodes.slice(index * 64, (index + 1) * 64));
    const frames = [...promptFrames, ...promptFrames];
    const close = decoded => decoded.bitmaps.forEach(bitmap => bitmap.close());
    const runDecode = async (decoder, batchSize) => {
      const decoded = await decoder.decode(frames, {batchSize});
      close(decoded);
      return decoded.seconds;
    };

    close(await webgpu.decode([frames[0]], {batchSize: 1}));
    close(await wasm.decode([frames[0]], {batchSize: 1}));
    const webgpuSeconds = [];
    const wasmSeconds = [];
    for (let repeat = 0; repeat < repeats; repeat++) {
      webgpuSeconds.push(await runDecode(webgpu, 2));
      console.log(`BENCH WebGPU decode ${repeat + 1}/${repeats}`);
    }
    for (let repeat = 0; repeat < repeats; repeat++) {
      wasmSeconds.push(await runDecode(wasm, 4));
      console.log(`BENCH WASM decode ${repeat + 1}/${repeats}`);
    }

    const parityImage = await createImageBitmap(await fetch("/model/codec-parity-input.png").then(response => response.blob()));
    const canvas = new OffscreenCanvas(256, 256);
    const context = canvas.getContext("2d", {willReadFrequently: true});
    context.drawImage(parityImage, 0, 0);
    parityImage.close();
    const nchw = FSQWebGPUCodec.imageDataToNCHW(context.getImageData(0, 0, 256, 256));
    await webgpu.encodeNCHW(nchw);
    await wasmEncoder.encodeNCHW(nchw);
    const encodeSeconds = [];
    const wasmEncodeSeconds = [];
    for (let repeat = 0; repeat < 20; repeat++) {
      encodeSeconds.push((await webgpu.encodeNCHW(nchw)).seconds);
      if ((repeat + 1) % 5 === 0) console.log(`BENCH WebGPU encode ${repeat + 1}/20`);
    }
    for (let repeat = 0; repeat < 20; repeat++) {
      wasmEncodeSeconds.push((await wasmEncoder.encodeNCHW(nchw)).seconds);
      if ((repeat + 1) % 5 === 0) console.log(`BENCH WASM encode ${repeat + 1}/20`);
    }

    const median = values => [...values].sort((left, right) => left - right)[Math.floor(values.length / 2)];
    const webgpuMedian = median(webgpuSeconds);
    const wasmMedian = median(wasmSeconds);
    const encodeMedian = median(encodeSeconds);
    const wasmEncodeMedian = median(wasmEncodeSeconds);
    return {
      platform: navigator.userAgent,
      frames: frames.length,
      repeats,
      timings_include: "GPU/CPU execution, GPU readback, sigmoid/RGBA conversion, and ImageBitmap creation",
      webgpu_decode_seconds: webgpuSeconds,
      wasm_decode_seconds: wasmSeconds,
      webgpu_decode_median_seconds: webgpuMedian,
      wasm_decode_median_seconds: wasmMedian,
      decode_speedup: wasmMedian / webgpuMedian,
      webgpu_decode_fps: frames.length / webgpuMedian,
      wasm_decode_fps: frames.length / wasmMedian,
      webgpu_encode_median_seconds: encodeMedian,
      wasm_encode_median_seconds: wasmEncodeMedian,
      encode_speedup: wasmEncodeMedian / encodeMedian,
      webgpu_encode_fps: 1 / encodeMedian,
      wasm_encode_fps: 1 / wasmEncodeMedian,
    };
  }, {repeats});
  console.log(JSON.stringify(result, null, 2));
} finally {
  clearTimeout(hardTimeout);
  if (browser) await browser.close();
}
