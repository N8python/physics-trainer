import {TinyWorldWebGPUEngine, TOKENS} from "./webgpu-engine.js";
import {FSQWebGPUCodec} from "./fsq-webgpu.js";

const $ = selector => document.querySelector(selector);
const ui = {
  headerDot: $("#headerDot"), headerStatus: $("#headerStatus"), checkpoint: $("#checkpointStep"),
  canvas: $("#worldCanvas"), placeholder: $("#canvasPlaceholder"), sceneLabel: $("#sceneLabel"),
  stagePhase: $("#stagePhase"), play: $("#playButton"), scrubber: $("#scrubber"),
  playhead: $("#timelinePlayhead"), timecode: $("#timecode"), ballCount: $("#ballCount"),
  variant: $("#promptVariant"), facts: $("#sceneFacts"), temperature: $("#temperature"),
  temperatureValue: $("#temperatureValue"), minP: $("#minP"), minPValue: $("#minPValue"),
  randomSeed: $("#randomSeed"), load: $("#loadButton"), sample: $("#sampleButton"),
  progress: $("#progressBar"), runPhase: $("#runPhase"), runDetail: $("#runDetail"),
  runMetric: $("#runMetric"), log: $("#inferenceLog"), kvMetric: $("#kvMetric"),
  decodeMetric: $("#decodeMetric"),
};

const ctx = ui.canvas.getContext("2d", {alpha: false});
let manifest;
let promptBank;
let currentPrompt;
let engine;
let decoder;
let frames = [];
let previewBitmap = null;
let currentFrame = 0;
let playing = false;
let playbackStarted = 0;
let playbackOriginFrame = 0;
let animationFrame = null;
let busy = false;

function appendLog(message) {
  const timestamp = new Date().toLocaleTimeString([], {hour12: false});
  ui.log.textContent += `\n${timestamp}  ${message}`;
  ui.log.scrollTop = ui.log.scrollHeight;
}

function setHeader(state, text) {
  ui.headerDot.className = `status-dot ${state}`;
  ui.headerStatus.textContent = text;
}

function formatBytes(bytes) {
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

function setProgress(phase, detail, fraction = 0, metric = "—") {
  ui.runPhase.textContent = phase.toUpperCase();
  ui.runDetail.textContent = detail;
  ui.progress.style.width = `${Math.max(0, Math.min(1, fraction)) * 100}%`;
  ui.runMetric.textContent = metric;
}

function handleProgress(event) {
  const fraction = event.total ? event.done / event.total : 0;
  if (event.phase === "download") setProgress("Download", "Fetching group-int8 transformer weights", fraction, event.total ? `${formatBytes(event.done)} / ${formatBytes(event.total)}` : formatBytes(event.done));
  else if (event.phase === "upload") setProgress("Upload", "Moving quantized tensors into GPU memory", fraction, `${event.done} / ${event.total}`);
  else if (event.phase === "compile" || event.phase === "gpu") setProgress("Compile", event.label, .05, "WEBGPU");
  else if (event.phase === "codec-download") setProgress("Download", "Fetching FSQ encoder + decoder weights", fraction, event.total ? `${formatBytes(event.done)} / ${formatBytes(event.total)}` : formatBytes(event.done));
  else if (event.phase === "codec-compile") setProgress("Compile", event.label, .75, "WEBGPU");
  else if (event.phase === "prefill") setProgress("Prefill", "Encoding four seconds of observed motion", fraction, `${event.done} / ${event.total} TOKENS`);
  else if (event.phase === "generate") setProgress("Sample", "Predicting the next four seconds token by token", fraction, `${event.done} / ${event.total} TOKENS`);
  else if (event.phase === "decode") setProgress("Decode", "Reconstructing 64 video frames", fraction, `${event.done} / ${event.total} FRAMES`);
}

function meanSpeed(prompt) {
  if (!prompt.velocities.length) return 0;
  return prompt.velocities.reduce((sum, [x, y]) => sum + Math.hypot(x, y), 0) / prompt.velocities.length;
}

function promptsForCount(value) {
  if (value === "random") return promptBank.prompts.filter(prompt => prompt.count > 0);
  return promptBank.prompts.filter(prompt => prompt.count === Number(value));
}

function refreshVariants() {
  const candidates = promptsForCount(ui.ballCount.value);
  ui.variant.replaceChildren();
  for (const prompt of candidates) {
    const option = document.createElement("option");
    option.value = prompt.id;
    option.textContent = ui.ballCount.value === "random" ? prompt.label : `Sample ${candidates.indexOf(prompt) + 1} · seed ${prompt.seed}`;
    ui.variant.append(option);
  }
  selectPrompt(candidates[0]);
}

async function selectPrompt(prompt) {
  currentPrompt = prompt;
  if (!prompt) return;
  ui.sceneLabel.textContent = prompt.label;
  const colors = prompt.colors.length ? prompt.colors.join(" · ") : "white only";
  ui.facts.innerHTML = `<p><span>Colors</span><strong>${colors}</strong></p><p><span>Mean speed</span><strong>${meanSpeed(prompt).toFixed(1)} px/s</strong></p><p><span>Observed</span><strong>4.0 seconds</strong></p>`;
  if (decoder?.ready) {
    try {
      const firstCodes = prompt.frame_codes.slice(0, TOKENS.TOKENS_PER_FRAME);
      const result = await decoder.decode([firstCodes], {batchSize: 1});
      previewBitmap?.close?.();
      previewBitmap = result.bitmaps[0];
      ui.placeholder.classList.add("hidden");
      ctx.drawImage(previewBitmap, 0, 0, 256, 256);
    } catch (error) {
      appendLog(`Prompt preview failed: ${error.message}`);
    }
  }
}

function promptTokens(prompt) {
  const tokens = [TOKENS.BOS];
  for (let frame = 0; frame < promptBank.prompt_frames; frame++) {
    const start = frame * TOKENS.TOKENS_PER_FRAME;
    tokens.push(TOKENS.FRAME_START, ...prompt.frame_codes.slice(start, start + TOKENS.TOKENS_PER_FRAME));
  }
  return tokens;
}

function drawFrame(index) {
  if (!frames.length) return;
  currentFrame = Math.max(0, Math.min(frames.length - 1, index));
  ctx.drawImage(frames[currentFrame], 0, 0, 256, 256);
  ui.scrubber.value = String(currentFrame);
  ui.playhead.style.left = `${(currentFrame / 63) * 100}%`;
  const seconds = currentFrame / promptBank.fps;
  ui.timecode.textContent = `00:${seconds.toFixed(1).padStart(4, "0")}`;
  const continuation = currentFrame >= promptBank.prompt_frames;
  ui.stagePhase.textContent = `${continuation ? "MODEL" : "PROMPT"} · ${seconds.toFixed(1)}s`;
  ui.stagePhase.style.color = continuation ? "var(--coral)" : "var(--acid)";
}

function stopPlayback() {
  playing = false;
  ui.play.classList.remove("playing");
  if (animationFrame) cancelAnimationFrame(animationFrame);
  animationFrame = null;
}

function playbackTick(now) {
  if (!playing) return;
  const elapsedFrames = Math.floor((now - playbackStarted) * promptBank.fps / 1000);
  const frame = playbackOriginFrame + elapsedFrames;
  if (frame >= frames.length) {
    drawFrame(frames.length - 1);
    stopPlayback();
    return;
  }
  drawFrame(frame);
  animationFrame = requestAnimationFrame(playbackTick);
}

function togglePlayback() {
  if (!frames.length) return;
  if (playing) { stopPlayback(); return; }
  if (currentFrame >= frames.length - 1) drawFrame(0);
  playing = true;
  ui.play.classList.add("playing");
  playbackOriginFrame = currentFrame;
  playbackStarted = performance.now();
  animationFrame = requestAnimationFrame(playbackTick);
}

async function loadModels() {
  if (busy || engine?.ready) return;
  busy = true;
  setHeader("busy", "LOADING MODEL");
  ui.load.disabled = true;
  try {
    engine = new TinyWorldWebGPUEngine({onProgress: handleProgress, onLog: appendLog});
    decoder = new FSQWebGPUCodec({maxBatchSize: 2, onProgress: handleProgress, onLog: appendLog});
    const transformerUrl = `./model/${manifest.transformer.path}`;
    const codecUrl = `./model/${manifest.codec.path}`;
    const info = await engine.initialize(transformerUrl);
    ui.kvMetric.textContent = info.f16KV ? "F16 · GPU" : "F32 · GPU";
    const decoderInfo = await decoder.initialize(codecUrl, {device: engine.device});
    ui.decodeMetric.textContent = "WEBGPU · RAW";
    setProgress("Parity", "Checking transformer and FSQ codec against PyTorch", .9, "GPU ↔ CPU");
    const [parity, codecParity] = await Promise.all([
      engine.parityCheck(promptBank.parity),
      decoder.parityCheck({
        metadataUrl: "./model/codec-parity.json",
        inputUrl: "./model/codec-parity-input.png",
        expectedLogitsUrl: "./model/codec-parity-decoder-logits.f32",
      }),
    ]);
    appendLog(`Transformer parity · top-1 ${parity.webgpuTopId === parity.referenceTopId ? "match" : "diff"}; top-16 overlap ${parity.top16Overlap}/16; max selected logit Δ ${parity.maxReferenceTopLogitDelta.toFixed(3)}`);
    appendLog(`FSQ parity · encoder ${codecParity.codeMatches}/${codecParity.codeCount} exact tokens; decoder mean |Δ| ${codecParity.decoderMeanAbsoluteError.toExponential(2)} · max ${codecParity.decoderMaximumAbsoluteError.toExponential(2)}`);
    if (codecParity.codeMatches !== codecParity.codeCount || codecParity.decoderMaximumAbsoluteError > 1e-3) throw new Error("Handrolled FSQ codec failed its PyTorch parity check.");
    setHeader("ready", "MODEL READY");
    setProgress("Ready", "Choose an initial scene, then sample its future", 1, `TOP-16 ${parity.top16Overlap}/16`);
    ui.load.querySelector("span").textContent = "Model loaded locally";
    ui.load.querySelector("small").textContent = `INT8 · STEP ${info.checkpointStep}`;
    ui.sample.disabled = false;
    await selectPrompt(currentPrompt);
  } catch (error) {
    console.error(error);
    appendLog(`ERROR · ${error.stack || error.message}`);
    setHeader("error", "LOAD FAILED");
    setProgress("Error", error.message, 0, "SEE LOG");
    ui.load.disabled = false;
  } finally {
    busy = false;
  }
}

async function sampleVideo() {
  if (busy || !engine?.ready) return;
  busy = true;
  stopPlayback();
  ui.sample.disabled = true;
  ui.load.disabled = true;
  setHeader("busy", "SAMPLING FUTURE");
  try {
    let prompt = currentPrompt;
    if (ui.ballCount.value === "random") {
      const candidates = promptsForCount("random");
      prompt = candidates[Math.floor(Math.random() * candidates.length)];
      ui.variant.value = prompt.id;
      await selectPrompt(prompt);
    }
    appendLog(`Sampling ${prompt.label} · temp ${ui.temperature.value} · min-p ${ui.minP.value} · seed ${ui.randomSeed.value}`);
    const generated = await engine.generate(promptTokens(prompt), {
      temperature: Number(ui.temperature.value),
      minP: Number(ui.minP.value),
      seed: Number(ui.randomSeed.value),
    });
    appendLog(`Transformer · prefill ${generated.prefillSeconds.toFixed(2)}s · generation ${generated.generationSeconds.toFixed(2)}s · ${generated.tokensPerSecond.toFixed(1)} tok/s`);
    const decoded = await decoder.decode(generated.frameCodes, {batchSize: 2});
    for (const bitmap of frames) bitmap.close?.();
    frames = decoded.bitmaps;
    appendLog(`Handrolled FSQ WebGPU decoder · ${decoded.seconds.toFixed(2)}s for ${frames.length} frames`);
    ui.decodeMetric.textContent = `${decoded.seconds.toFixed(1)}s / 64`;
    ui.placeholder.classList.add("hidden");
    ui.play.disabled = false;
    ui.scrubber.disabled = false;
    drawFrame(0);
    setHeader("ready", "ROLLOUT READY");
    setProgress("Complete", "Eight-second rollout is ready to play", 1, `${generated.tokensPerSecond.toFixed(1)} TOK/S`);
    togglePlayback();
  } catch (error) {
    console.error(error);
    appendLog(`ERROR · ${error.stack || error.message}`);
    setHeader("error", "SAMPLE FAILED");
    setProgress("Error", error.message, 0, "SEE LOG");
  } finally {
    busy = false;
    ui.sample.disabled = !engine?.ready;
    ui.load.disabled = true;
  }
}

async function bootstrap() {
  try {
    [manifest, promptBank] = await Promise.all([
      fetch("./model/manifest.json").then(response => response.json()),
      fetch("./model/prompts.json").then(response => response.json()),
    ]);
    ui.checkpoint.textContent = manifest.checkpoint_step;
    appendLog(`Manifest · transformer ${formatBytes(manifest.transformer.bytes)} · FSQ codec ${formatBytes(manifest.codec.bytes)} · ${promptBank.prompts.length} prompts`);
    refreshVariants();
  } catch (error) {
    appendLog(`Could not load app manifest: ${error.message}`);
    setHeader("error", "ASSETS MISSING");
    ui.load.disabled = true;
  }
}

ui.ballCount.addEventListener("change", refreshVariants);
ui.variant.addEventListener("change", () => selectPrompt(promptBank.prompts.find(prompt => prompt.id === ui.variant.value)));
ui.temperature.addEventListener("input", () => { ui.temperatureValue.textContent = Number(ui.temperature.value).toFixed(2); });
ui.minP.addEventListener("input", () => { ui.minPValue.textContent = Number(ui.minP.value).toFixed(2); });
ui.load.addEventListener("click", loadModels);
ui.sample.addEventListener("click", sampleVideo);
ui.play.addEventListener("click", togglePlayback);
ui.scrubber.addEventListener("input", () => { stopPlayback(); drawFrame(Number(ui.scrubber.value)); });

bootstrap();
