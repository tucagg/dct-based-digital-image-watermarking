/**
 * IZLAB browser engine.
 *
 * This file intentionally has no framework or network dependency. It contains
 * the grayscale image representation, block-DCT implementation, robustness
 * attacks, quality metrics, and DOM orchestration required by the static app.
 * Keeping the numerical core here allows GitHub Pages to run the full workflow
 * without a backend or build step.
 */
"use strict";

const BLOCK = 8;
const COEFFICIENT = [3, 2];
const MAX_DIMENSION = 512;

const state = {
  cover: null,
  watermark: null,
  embedded: null,
  preparedBits: null,
  cleanRecovered: null,
  strength: 24,
  lastAttack: null,
  suite: [],
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const nextFrame = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
const clampByte = value => Math.max(0, Math.min(255, Math.round(value)));

// -----------------------------------------------------------------------------
// Grayscale image representation and browser I/O
// -----------------------------------------------------------------------------

function grayImage(width, height, data) {
  return { width, height, data: data instanceof Uint8ClampedArray ? data : new Uint8ClampedArray(data) };
}

function copyImage(image) {
  return grayImage(image.width, image.height, new Uint8ClampedArray(image.data));
}

function renderGray(canvas, image) {
  const context = canvas.getContext("2d", { alpha: false });
  canvas.width = image.width;
  canvas.height = image.height;
  const rgba = context.createImageData(image.width, image.height);
  for (let index = 0; index < image.data.length; index += 1) {
    const value = image.data[index];
    const offset = index * 4;
    rgba.data[offset] = value;
    rgba.data[offset + 1] = value;
    rgba.data[offset + 2] = value;
    rgba.data[offset + 3] = 255;
  }
  context.putImageData(rgba, 0, 0);
}

function imageToCanvas(image) {
  const canvas = document.createElement("canvas");
  renderGray(canvas, image);
  return canvas;
}

function canvasToGray(canvas) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const data = new Uint8ClampedArray(canvas.width * canvas.height);
  for (let index = 0; index < data.length; index += 1) {
    const offset = index * 4;
    data[index] = clampByte(0.299 * rgba[offset] + 0.587 * rgba[offset + 1] + 0.114 * rgba[offset + 2]);
  }
  return grayImage(canvas.width, canvas.height, data);
}

async function loadImageBlob(blob, maxDimension = MAX_DIMENSION) {
  let source;
  if (typeof createImageBitmap === "function") {
    source = await createImageBitmap(blob);
  } else {
    source = await new Promise((resolve, reject) => {
      const image = new Image();
      const url = URL.createObjectURL(blob);
      image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
      image.onerror = () => { URL.revokeObjectURL(url); reject(new Error("Image decoding failed")); };
      image.src = url;
    });
  }
  const scale = Math.min(1, maxDimension / Math.max(source.width, source.height));
  const width = Math.max(8, Math.round(source.width * scale));
  const height = Math.max(8, Math.round(source.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  context.fillStyle = "white";
  context.fillRect(0, 0, width, height);
  context.drawImage(source, 0, 0, width, height);
  if (typeof source.close === "function") source.close();
  return canvasToGray(canvas);
}

function sampleCover() {
  const width = 384;
  const height = 288;
  const data = new Uint8ClampedArray(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const radial = Math.hypot(x - width * .68, y - height * .37);
      const texture = 18 * Math.sin(x / 11) + 12 * Math.cos(y / 17) + 8 * Math.sin((x + y) / 7);
      let value = 42 + 145 * (x / width) + 34 * (y / height) + texture;
      if (radial < 58) value += 55 - radial * .42;
      if (x > 44 && x < 145 && y > 56 && y < 202) value -= 38;
      if (x > 62 && x < 128 && y > 73 && y < 185) value += 52;
      data[y * width + x] = clampByte(value);
    }
  }
  return grayImage(width, height, data);
}

function sampleWatermark() {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const context = canvas.getContext("2d", { alpha: false });
  context.fillStyle = "black";
  context.fillRect(0, 0, 64, 64);
  context.strokeStyle = "white";
  context.lineWidth = 3;
  context.strokeRect(4.5, 4.5, 55, 55);
  context.fillStyle = "white";
  context.font = "900 29px Arial, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText("IZ", 31, 33);
  const image = canvasToGray(canvas);
  for (let index = 0; index < image.data.length; index += 1) image.data[index] = image.data[index] >= 128 ? 255 : 0;
  return image;
}

const cosTable = Array.from({ length: BLOCK }, (_, frequency) =>
  Array.from({ length: BLOCK }, (_, position) => Math.cos(((2 * position + 1) * frequency * Math.PI) / (2 * BLOCK)))
);
const alpha = Array.from({ length: BLOCK }, (_, index) => index === 0 ? 1 / Math.sqrt(BLOCK) : Math.sqrt(2 / BLOCK));

// -----------------------------------------------------------------------------
// Orthonormal 8×8 DCT watermarking core
// -----------------------------------------------------------------------------

function dctBlock(image, startX, startY) {
  const coefficients = new Float64Array(BLOCK * BLOCK);
  for (let u = 0; u < BLOCK; u += 1) {
    for (let v = 0; v < BLOCK; v += 1) {
      let sum = 0;
      for (let y = 0; y < BLOCK; y += 1) {
        const row = (startY + y) * image.width + startX;
        for (let x = 0; x < BLOCK; x += 1) {
          sum += image.data[row + x] * cosTable[u][y] * cosTable[v][x];
        }
      }
      coefficients[u * BLOCK + v] = alpha[u] * alpha[v] * sum;
    }
  }
  return coefficients;
}

function coefficientAt(image, startX, startY, u, v) {
  // Extraction needs only one coefficient. Computing it directly avoids the
  // allocation and cost of a complete 8×8 coefficient matrix for every block.
  let sum = 0;
  for (let y = 0; y < BLOCK; y += 1) {
    const row = (startY + y) * image.width + startX;
    for (let x = 0; x < BLOCK; x += 1) sum += image.data[row + x] * cosTable[u][y] * cosTable[v][x];
  }
  return alpha[u] * alpha[v] * sum;
}

function writeIdctBlock(target, coefficients, startX, startY) {
  for (let y = 0; y < BLOCK; y += 1) {
    const row = (startY + y) * target.width + startX;
    for (let x = 0; x < BLOCK; x += 1) {
      let sum = 0;
      for (let u = 0; u < BLOCK; u += 1) {
        for (let v = 0; v < BLOCK; v += 1) {
          sum += alpha[u] * alpha[v] * coefficients[u * BLOCK + v] * cosTable[u][y] * cosTable[v][x];
        }
      }
      target.data[row + x] = clampByte(sum);
    }
  }
}

function capacity(image) {
  return { rows: Math.floor(image.height / BLOCK), cols: Math.floor(image.width / BLOCK) };
}

function prepareWatermark(watermark, cover) {
  const { rows, cols } = capacity(cover);
  const bits = new Uint8Array(rows * cols);
  for (let row = 0; row < rows; row += 1) {
    const sourceY = Math.min(watermark.height - 1, Math.floor(((row + .5) * watermark.height) / rows));
    for (let col = 0; col < cols; col += 1) {
      const sourceX = Math.min(watermark.width - 1, Math.floor(((col + .5) * watermark.width) / cols));
      bits[row * cols + col] = watermark.data[sourceY * watermark.width + sourceX] >= 128 ? 1 : 0;
    }
  }
  return { rows, cols, bits };
}

function expandBits(prepared, width, height) {
  const data = new Uint8ClampedArray(width * height);
  for (let y = 0; y < height; y += 1) {
    const row = Math.min(prepared.rows - 1, Math.floor((y * prepared.rows) / height));
    for (let x = 0; x < width; x += 1) {
      const col = Math.min(prepared.cols - 1, Math.floor((x * prepared.cols) / width));
      data[y * width + x] = prepared.bits[row * prepared.cols + col] ? 255 : 0;
    }
  }
  return grayImage(width, height, data);
}

function embedWatermark(cover, watermark, strength) {
  const prepared = prepareWatermark(watermark, cover);
  const result = copyImage(cover);
  const [u, v] = COEFFICIENT;
  for (let row = 0; row < prepared.rows; row += 1) {
    for (let col = 0; col < prepared.cols; col += 1) {
      const startX = col * BLOCK;
      const startY = row * BLOCK;
      const coefficients = dctBlock(cover, startX, startY);
      // The watermark bit is encoded as the direction of a known coefficient
      // shift. The extractor later reads the sign of this change.
      coefficients[u * BLOCK + v] += prepared.bits[row * prepared.cols + col] ? strength : -strength;
      writeIdctBlock(result, coefficients, startX, startY);
    }
  }
  return { image: result, prepared };
}

function extractWatermark(original, candidate, preparedShape) {
  const rows = preparedShape.rows;
  const cols = preparedShape.cols;
  const bits = new Uint8Array(rows * cols);
  const [u, v] = COEFFICIENT;
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const x = col * BLOCK;
      const y = row * BLOCK;
      // Non-blind extraction compares the candidate coefficient with the same
      // location in the original cover. Matching dimensions are therefore a
      // deliberate requirement of this implementation.
      const difference = coefficientAt(candidate, x, y, u, v) - coefficientAt(original, x, y, u, v);
      bits[row * cols + col] = difference >= 0 ? 1 : 0;
    }
  }
  return { rows, cols, bits };
}

// -----------------------------------------------------------------------------
// Objective quality and binary recovery metrics
// -----------------------------------------------------------------------------

function mse(first, second) {
  if (first.width !== second.width || first.height !== second.height) throw new Error("Image sizes do not match");
  let total = 0;
  for (let index = 0; index < first.data.length; index += 1) {
    const difference = first.data[index] - second.data[index];
    total += difference * difference;
  }
  return total / first.data.length;
}

function psnrFromMse(value) {
  return value === 0 ? Infinity : 10 * Math.log10((255 * 255) / value);
}

function bitErrorRate(target, recovered) {
  let errors = 0;
  for (let index = 0; index < target.bits.length; index += 1) if (target.bits[index] !== recovered.bits[index]) errors += 1;
  return errors / target.bits.length;
}

function quality(first, second) {
  const error = mse(first, second);
  return { mse: error, psnr: psnrFromMse(error) };
}

// -----------------------------------------------------------------------------
// Deterministic robustness attacks
// -----------------------------------------------------------------------------

function seededRandom(seed = 42) {
  // A small linear congruential generator keeps browser noise runs repeatable.
  let value = seed >>> 0;
  return () => {
    value = (1664525 * value + 1013904223) >>> 0;
    return value / 4294967296;
  };
}

function gaussianNoise(image, sigma, seed = 42) {
  const random = seededRandom(seed);
  const result = copyImage(image);
  for (let index = 0; index < result.data.length; index += 2) {
    const first = Math.max(Number.EPSILON, random());
    const second = random();
    const radius = Math.sqrt(-2 * Math.log(first));
    result.data[index] = clampByte(result.data[index] + sigma * radius * Math.cos(2 * Math.PI * second));
    if (index + 1 < result.data.length) result.data[index + 1] = clampByte(result.data[index + 1] + sigma * radius * Math.sin(2 * Math.PI * second));
  }
  return result;
}

function saltPepper(image, amount, seed = 42) {
  const random = seededRandom(seed);
  const result = copyImage(image);
  for (let index = 0; index < result.data.length; index += 1) {
    const sample = random();
    if (sample < amount / 2) result.data[index] = 0;
    else if (sample < amount) result.data[index] = 255;
  }
  return result;
}

function gaussianKernel(sigma) {
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = [];
  let total = 0;
  for (let index = -radius; index <= radius; index += 1) {
    const value = Math.exp(-(index * index) / (2 * sigma * sigma));
    kernel.push(value);
    total += value;
  }
  return kernel.map(value => value / total);
}

function gaussianFilter(image, sigma) {
  // Gaussian kernels are separable, so two one-dimensional passes produce the
  // same result with substantially less work than a full two-dimensional pass.
  const kernel = gaussianKernel(sigma);
  const radius = Math.floor(kernel.length / 2);
  const horizontal = new Float64Array(image.data.length);
  const result = grayImage(image.width, image.height, new Uint8ClampedArray(image.data.length));
  for (let y = 0; y < image.height; y += 1) {
    for (let x = 0; x < image.width; x += 1) {
      let total = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const sampleX = Math.max(0, Math.min(image.width - 1, x + k));
        total += image.data[y * image.width + sampleX] * kernel[k + radius];
      }
      horizontal[y * image.width + x] = total;
    }
  }
  for (let y = 0; y < image.height; y += 1) {
    for (let x = 0; x < image.width; x += 1) {
      let total = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const sampleY = Math.max(0, Math.min(image.height - 1, y + k));
        total += horizontal[sampleY * image.width + x] * kernel[k + radius];
      }
      result.data[y * image.width + x] = clampByte(total);
    }
  }
  return result;
}

function medianFilter(image, size) {
  const radius = Math.floor(size / 2);
  const result = grayImage(image.width, image.height, new Uint8ClampedArray(image.data.length));
  const values = new Array(size * size);
  for (let y = 0; y < image.height; y += 1) {
    for (let x = 0; x < image.width; x += 1) {
      let count = 0;
      for (let dy = -radius; dy <= radius; dy += 1) {
        const sampleY = Math.max(0, Math.min(image.height - 1, y + dy));
        for (let dx = -radius; dx <= radius; dx += 1) {
          const sampleX = Math.max(0, Math.min(image.width - 1, x + dx));
          values[count++] = image.data[sampleY * image.width + sampleX];
        }
      }
      values.sort((a, b) => a - b);
      result.data[y * image.width + x] = values[Math.floor(count / 2)];
    }
  }
  return result;
}

function subsample(image, factor) {
  const result = grayImage(image.width, image.height, new Uint8ClampedArray(image.data.length));
  for (let y = 0; y < image.height; y += 1) {
    const sourceY = Math.floor(y / factor) * factor;
    for (let x = 0; x < image.width; x += 1) {
      const sourceX = Math.floor(x / factor) * factor;
      result.data[y * image.width + x] = image.data[sourceY * image.width + sourceX];
    }
  }
  return result;
}

async function jpegCompression(image, quality) {
  const canvas = imageToCanvas(image);
  const blob = await new Promise((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error("JPEG conversion failed")), "image/jpeg", quality / 100));
  return loadImageBlob(blob, Math.max(image.width, image.height));
}

async function applyAttack(type, params) {
  switch (type) {
    case "jpeg": return jpegCompression(state.embedded, params.quality);
    case "gaussian_noise": return gaussianNoise(state.embedded, params.sigma);
    case "salt_pepper": return saltPepper(state.embedded, params.amount);
    case "gaussian_filter": return gaussianFilter(state.embedded, params.sigma);
    case "median_filter": return medianFilter(state.embedded, params.size);
    case "subsampling": return subsample(state.embedded, params.factor);
    default: throw new Error(`Unknown attack: ${type}`);
  }
}

const attackDefinitions = {
  jpeg: { label: "JPEG compression", parameter: "quality", min: 10, max: 100, step: 5, value: 70, format: value => `Q=${value}` },
  gaussian_noise: { label: "Gaussian noise", parameter: "sigma", min: 1, max: 30, step: 1, value: 10, format: value => `σ=${value}` },
  salt_pepper: { label: "Salt-and-pepper noise", parameter: "amount", min: 1, max: 10, step: 1, value: 2, format: value => `p=${(value / 100).toFixed(2)}` },
  gaussian_filter: { label: "Gaussian low-pass filter", parameter: "sigma", min: .4, max: 2, step: .2, value: 1.2, format: value => `σ=${Number(value).toFixed(1)}` },
  median_filter: { label: "Median filter", parameter: "size", min: 3, max: 5, step: 2, value: 3, format: value => `${value}×${value}` },
  subsampling: { label: "Subsampling", parameter: "factor", min: 2, max: 4, step: 2, value: 2, format: value => `×${value}` },
};

const suiteSettings = [
  ["jpeg", { quality: 90 }], ["jpeg", { quality: 70 }], ["jpeg", { quality: 50 }],
  ["gaussian_noise", { sigma: 5 }], ["gaussian_noise", { sigma: 10 }],
  ["salt_pepper", { amount: .01 }], ["salt_pepper", { amount: .03 }],
  ["gaussian_filter", { sigma: .8 }], ["gaussian_filter", { sigma: 1.2 }],
  ["median_filter", { size: 3 }], ["median_filter", { size: 5 }],
  ["subsampling", { factor: 2 }], ["subsampling", { factor: 4 }],
];

// -----------------------------------------------------------------------------
// View-model helpers and interaction orchestration
// -----------------------------------------------------------------------------

function formatNumber(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : "∞";
}

function metricCard(label, value, meta) {
  return `<div class="metric"><small>${label}</small><strong>${value}</strong><em>${meta}</em></div>`;
}

function updateCapacity() {
  const { rows, cols } = capacity(state.cover);
  const element = $("#capacityStrip");
  element.innerHTML = [
    ["Cover size", `${state.cover.width}×${state.cover.height}`, "grayscale pixels"],
    ["DCT grid", `${cols}×${rows}`, `${rows * cols} complete blocks`],
    ["Watermark", `${state.watermark.width}×${state.watermark.height}`, "nearest-neighbor binary map"],
    ["Capacity", `${rows * cols}`, "one bit per block"],
  ].map(item => `<div><small>${item[0]}</small><strong>${item[1]}</strong><em>${item[2]}</em></div>`).join("");
}

function setStatus(text, busy = false) {
  const pill = $("#statusPill");
  pill.lastChild.textContent = ` ${text}`;
  pill.querySelector("span").style.background = busy ? "var(--amber)" : "var(--teal)";
}

function resetComputed() {
  state.embedded = null;
  state.preparedBits = null;
  state.cleanRecovered = null;
  state.lastAttack = null;
  state.suite = [];
  $("#embeddingResults").hidden = true;
  $("#toAttacks").disabled = true;
  $("#suiteResults").hidden = true;
  $("#attackOutput").innerHTML = `<div class="empty-state"><div>⌁</div><strong>No attack result yet</strong><p>Choose an attack to inspect the attacked image and recovered watermark.</p></div>`;
}

function switchStep(number) {
  $$(".step").forEach(button => button.classList.toggle("is-active", Number(button.dataset.step) === number));
  $$(".panel").forEach(panel => {
    const active = Number(panel.dataset.panel) === number;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  $("#workspace").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function replaceImage(input, target) {
  const file = input.files?.[0];
  if (!file) return;
  try {
    setStatus("Loading image", true);
    const image = await loadImageBlob(file);
    state[target] = image;
    renderGray(target === "cover" ? $("#coverCanvas") : $("#watermarkCanvas"), image);
    const meta = target === "cover" ? $("#coverMeta") : $("#watermarkMeta");
    meta.textContent = `${file.name} · ${image.width}×${image.height}${Math.max(image.width, image.height) === MAX_DIMENSION ? " · browser optimized" : ""}`;
    resetComputed();
    updateCapacity();
    setStatus("Inputs ready");
  } catch (error) {
    alert(`Image could not be loaded: ${error.message}`);
    setStatus("Input error");
  }
}

async function runEmbedding() {
  const button = $("#embedButton");
  const busy = $("#embedBusy");
  button.disabled = true;
  busy.hidden = false;
  setStatus("Embedding watermark", true);
  await nextFrame();
  try {
    state.strength = Number($("#strength").value);
    const output = embedWatermark(state.cover, state.watermark, state.strength);
    state.embedded = output.image;
    state.preparedBits = output.prepared;
    state.cleanRecovered = extractWatermark(state.cover, state.embedded, state.preparedBits);
    const imageMetrics = quality(state.cover, state.embedded);
    const cleanBer = bitErrorRate(state.preparedBits, state.cleanRecovered);
    const targetExpanded = expandBits(state.preparedBits, state.watermark.width, state.watermark.height);
    const recoveredExpanded = expandBits(state.cleanRecovered, state.watermark.width, state.watermark.height);
    const markMetrics = quality(targetExpanded, recoveredExpanded);
    $("#embeddingMetrics").innerHTML = [
      metricCard("Strength", state.strength.toFixed(0), "coefficient shift"),
      metricCard("Host PSNR", formatNumber(imageMetrics.psnr), "dB"),
      metricCard("Host MSE", formatNumber(imageMetrics.mse), "mean error"),
      metricCard("Clean BER", `${(cleanBer * 100).toFixed(2)}%`, markMetrics.mse === 0 ? "exact recovery" : "bit errors"),
    ].join("");
    renderGray($("#originalCanvas"), state.cover);
    renderGray($("#embeddedCanvas"), state.embedded);
    renderGray($("#cleanRecoveredCanvas"), recoveredExpanded);
    $("#embeddingResults").hidden = false;
    $("#toAttacks").disabled = false;
    setStatus("Embedding complete");
  } catch (error) {
    alert(`Embedding failed: ${error.message}`);
    setStatus("Embedding error");
  } finally {
    busy.hidden = true;
    button.disabled = false;
  }
}

function currentAttackParameters() {
  const type = $("#attackType").value;
  const definition = attackDefinitions[type];
  let value = Number($("#attackValue").value);
  if (type === "salt_pepper") value /= 100;
  return { type, params: { [definition.parameter]: value } };
}

function renderAttackParameter() {
  const type = $("#attackType").value;
  const definition = attackDefinitions[type];
  $("#attackParameter").innerHTML = `
    <label class="param-label" for="attackValue">Attack parameter</label>
    <div class="parameter-row">
      <output id="attackValueLabel">${definition.format(definition.value)}</output>
      <input id="attackValue" type="range" min="${definition.min}" max="${definition.max}" step="${definition.step}" value="${definition.value}">
    </div>`;
  $("#attackValue").addEventListener("input", event => { $("#attackValueLabel").textContent = definition.format(event.target.value); });
}

function attackTitle(type, params) {
  const definition = attackDefinitions[type];
  const raw = params[definition.parameter];
  const display = type === "salt_pepper" ? raw * 100 : raw;
  return `${definition.label} · ${definition.format(display)}`;
}

function evaluateResult(type, params, attacked) {
  const recovered = extractWatermark(state.cover, attacked, state.preparedBits);
  const imageMetrics = quality(state.cover, attacked);
  const targetExpanded = expandBits(state.preparedBits, state.watermark.width, state.watermark.height);
  const recoveredExpanded = expandBits(recovered, state.watermark.width, state.watermark.height);
  const watermarkMetrics = quality(targetExpanded, recoveredExpanded);
  const ber = bitErrorRate(state.preparedBits, recovered);
  return { type, params, title: attackTitle(type, params), attacked, recovered, recoveredExpanded, imageMetrics, watermarkMetrics, ber };
}

function showAttackResult(result) {
  const output = $("#attackOutput");
  output.innerHTML = `
    <div class="attack-preview">
      <div><h4>Attacked image</h4><div class="canvas-frame"><canvas id="attackedCanvas"></canvas></div></div>
      <div><h4>Recovered watermark</h4><div class="canvas-frame canvas-frame--mark"><canvas id="recoveredCanvas"></canvas></div></div>
    </div>
    <div class="attack-metrics">
      ${metricCard("Image PSNR", formatNumber(result.imageMetrics.psnr), "dB")}
      ${metricCard("Watermark PSNR", formatNumber(result.watermarkMetrics.psnr), "dB")}
      ${metricCard("BER", `${(result.ber * 100).toFixed(2)}%`, result.title)}
    </div>`;
  renderGray($("#attackedCanvas"), result.attacked);
  renderGray($("#recoveredCanvas"), result.recoveredExpanded);
}

async function runSelectedAttack() {
  if (!state.embedded) return;
  const { type, params } = currentAttackParameters();
  const busy = $("#attackBusy");
  $("#attackBusyText").textContent = "Running selected attack…";
  busy.hidden = false;
  $("#runAttack").disabled = true;
  setStatus("Testing attack", true);
  await nextFrame();
  try {
    const attacked = await applyAttack(type, params);
    state.lastAttack = evaluateResult(type, params, attacked);
    showAttackResult(state.lastAttack);
    setStatus("Attack complete");
  } catch (error) {
    alert(`Attack failed: ${error.message}`);
    setStatus("Attack error");
  } finally {
    busy.hidden = true;
    $("#runAttack").disabled = false;
  }
}

function renderSuiteTable() {
  $("#suiteTableBody").innerHTML = state.suite.map(result => {
    const recovery = Math.max(0, 100 * (1 - result.ber));
    return `<tr>
      <td>${result.title}</td>
      <td>${formatNumber(result.imageMetrics.psnr)} dB</td>
      <td>${formatNumber(result.watermarkMetrics.psnr)} dB</td>
      <td>${(result.ber * 100).toFixed(2)}%</td>
      <td><div class="recovery-bar" title="${recovery.toFixed(1)}% recovered"><span style="width:${recovery}%"></span></div></td>
    </tr>`;
  }).join("");
  $("#suiteResults").hidden = false;
}

async function runCompleteSuite() {
  if (!state.embedded) return;
  const busy = $("#attackBusy");
  const button = $("#runSuite");
  button.disabled = true;
  $("#runAttack").disabled = true;
  busy.hidden = false;
  state.suite = [];
  setStatus("Running complete suite", true);
  try {
    for (let index = 0; index < suiteSettings.length; index += 1) {
      const [type, params] = suiteSettings[index];
      $("#attackBusyText").textContent = `Case ${index + 1} / ${suiteSettings.length}: ${attackTitle(type, params)}`;
      await nextFrame();
      const attacked = await applyAttack(type, params);
      state.suite.push(evaluateResult(type, params, attacked));
    }
    state.suite.sort((a, b) => a.ber - b.ber || b.watermarkMetrics.psnr - a.watermarkMetrics.psnr);
    renderSuiteTable();
    showAttackResult(state.suite[0]);
    setStatus("13 attack settings complete");
  } catch (error) {
    alert(`Attack suite failed: ${error.message}`);
    setStatus("Suite error");
  } finally {
    busy.hidden = true;
    button.disabled = false;
    $("#runAttack").disabled = false;
  }
}

function downloadCanvas(canvas, filename) {
  canvas.toBlob(blob => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, "image/png");
}

function downloadCsv() {
  const rows = [["attack", "image_mse", "image_psnr", "watermark_mse", "watermark_psnr", "ber"]];
  for (const result of state.suite) rows.push([
    result.title,
    result.imageMetrics.mse,
    Number.isFinite(result.imageMetrics.psnr) ? result.imageMetrics.psnr : "Infinity",
    result.watermarkMetrics.mse,
    Number.isFinite(result.watermarkMetrics.psnr) ? result.watermarkMetrics.psnr : "Infinity",
    result.ber,
  ]);
  const csv = rows.map(row => row.map(value => `"${String(value).replaceAll('"', '""')}"`).join(",")).join("\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = "watermark_attack_results.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function initialize() {
  state.cover = sampleCover();
  state.watermark = sampleWatermark();
  renderGray($("#coverCanvas"), state.cover);
  renderGray($("#watermarkCanvas"), state.watermark);
  updateCapacity();
  renderAttackParameter();

  $$(".step").forEach(button => button.addEventListener("click", () => {
    const target = Number(button.dataset.step);
    if (target === 3 && !state.embedded) return;
    switchStep(target);
  }));
  $$("[data-back]").forEach(button => button.addEventListener("click", () => switchStep(Number(button.dataset.back))));
  $("#coverInput").addEventListener("change", event => replaceImage(event.target, "cover"));
  $("#watermarkInput").addEventListener("change", event => replaceImage(event.target, "watermark"));
  $("#toEmbed").addEventListener("click", () => switchStep(2));
  $("#strength").addEventListener("input", event => { $("#strengthValue").textContent = event.target.value; });
  $("#embedButton").addEventListener("click", runEmbedding);
  $("#toAttacks").addEventListener("click", () => switchStep(3));
  $("#attackType").addEventListener("change", renderAttackParameter);
  $("#runAttack").addEventListener("click", runSelectedAttack);
  $("#runSuite").addEventListener("click", runCompleteSuite);
  $("#downloadEmbedded").addEventListener("click", () => downloadCanvas($("#embeddedCanvas"), "dct_watermarked.png"));
  $("#downloadCsv").addEventListener("click", downloadCsv);
  $("#resetExperiment").addEventListener("click", () => {
    state.cover = sampleCover();
    state.watermark = sampleWatermark();
    renderGray($("#coverCanvas"), state.cover);
    renderGray($("#watermarkCanvas"), state.watermark);
    $("#coverMeta").textContent = "Generated sample";
    $("#watermarkMeta").textContent = "Generated IZ mark · binary";
    resetComputed();
    updateCapacity();
    switchStep(1);
    setStatus("Sample images ready");
  });
}

document.addEventListener("DOMContentLoaded", initialize);
