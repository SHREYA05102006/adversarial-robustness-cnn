import {
  ADAPTIVE_SELECTION,
  type AttackId,
  CIFAR10_CLASSES,
  CLEAN_ACCURACY,
  type ConcreteDefenseId,
  DEFENSE_ACCURACY,
  DEFENSES,
  type DefenseModeId,
  type ModelId,
  UNDEFENDED_ACCURACY,
  VALIDATION_DEFENSE_ACCURACY,
} from '../data/experimentData';

/**
 * Interface for future FastAPI + PyTorch backend integration.
 * Not yet connected; current demo runs 100% client-side via HTML5 Canvas.
 */
export interface FastApiInferenceRequest {
  model: ModelId;
  imageBase64: string;
  attack: {
    type: AttackId;
    epsilon: number;
    alpha?: number;
    steps?: number;
    randomStart?: boolean;
  };
  defense: DefenseModeId;
}

export interface FastApiInferenceResponse {
  predictedClass: string;
  topPredictions: ClassPrediction[];
  resolvedDefense: ConcreteDefenseId | 'None';
  inferenceLatencyMs: number;
  defenseLatencyMs: number;
}

export interface DefenseBackendClient {
  predict(request: FastApiInferenceRequest): Promise<FastApiInferenceResponse>;
}

export interface ClassPrediction {
  label: string;
  confidence: number;
}

export interface SimulationTelemetry {
  model: ModelId;
  attack: AttackId;
  requestedDefense: DefenseModeId;
  resolvedDefense: ConcreteDefenseId | 'None';
  isAdaptive: boolean;
  validationAccuracy: number | null;
  benchmarkAccuracy: number;
  undefendedAccuracy: number;
  latencyMs: number;
  topPredictions: ClassPrediction[];
}

export function resolveDefense(
  model: ModelId,
  attack: AttackId,
  defenseMode: DefenseModeId
): ConcreteDefenseId | 'None' {
  if (defenseMode === 'None') return 'None';
  if (defenseMode === 'Adaptive') {
    if (attack === 'None') return 'None';
    return ADAPTIVE_SELECTION[attack][model];
  }
  return defenseMode;
}

export function getTelemetry(
  model: ModelId,
  attack: AttackId,
  defenseMode: DefenseModeId,
  trueClass: string
): SimulationTelemetry {
  const resolvedDefense = resolveDefense(model, attack, defenseMode);
  const isAdaptive = defenseMode === 'Adaptive';

  let benchmarkAccuracy = CLEAN_ACCURACY[model];
  let undefendedAccuracy = CLEAN_ACCURACY[model];
  let validationAccuracy: number | null = null;

  if (attack !== 'None') {
    undefendedAccuracy = UNDEFENDED_ACCURACY[attack][model];
    if (resolvedDefense === 'None') {
      benchmarkAccuracy = undefendedAccuracy;
    } else {
      benchmarkAccuracy = DEFENSE_ACCURACY[attack][model][resolvedDefense];
      validationAccuracy = VALIDATION_DEFENSE_ACCURACY[attack][model][resolvedDefense];
    }
  }

  const latencyMs = resolvedDefense === 'None' ? 0 : DEFENSES[resolvedDefense].latencyMs;

  // Simulate realistic top-3 class confidence bars reflecting the accuracy shift
  const topPredictions = buildSimulatedPredictions(trueClass, benchmarkAccuracy);

  return {
    model,
    attack,
    requestedDefense: defenseMode,
    resolvedDefense,
    isAdaptive,
    validationAccuracy,
    benchmarkAccuracy,
    undefendedAccuracy,
    latencyMs,
    topPredictions,
  };
}

function buildSimulatedPredictions(trueClass: string, accuracyPct: number): ClassPrediction[] {
  const otherClasses = CIFAR10_CLASSES.filter((c) => c !== trueClass);
  const distractor1 = otherClasses[0] || 'Automobile';
  const distractor2 = otherClasses[2] || 'Ship';

  if (accuracyPct >= 80) {
    const p1 = Math.min(98.5, Math.max(82, accuracyPct + 1.4));
    const p2 = Number(((100 - p1) * 0.65).toFixed(1));
    const p3 = Number((100 - p1 - p2).toFixed(1));
    return [
      { label: trueClass, confidence: Number(p1.toFixed(1)) },
      { label: distractor1, confidence: p2 },
      { label: distractor2, confidence: p3 },
    ];
  }

  if (accuracyPct >= 25) {
    const p1 = Number(Math.min(72, Math.max(38, accuracyPct + 6)).toFixed(1));
    const p2 = Number(((100 - p1) * 0.58).toFixed(1));
    const p3 = Number((100 - p1 - p2).toFixed(1));
    return [
      { label: trueClass, confidence: p1 },
      { label: distractor1, confidence: p2 },
      { label: distractor2, confidence: p3 },
    ];
  }

  // Attacked / failed classification
  const pDistractor = Number((58 + (15 - Math.min(15, accuracyPct))).toFixed(1));
  const pTrue = Number(Math.max(2.1, accuracyPct * 0.9).toFixed(1));
  const pOther = Number(Math.max(1.5, 100 - pDistractor - pTrue).toFixed(1));
  return [
    { label: distractor1, confidence: pDistractor },
    { label: distractor2, confidence: pOther },
    { label: trueClass, confidence: pTrue },
  ];
}

/**
 * Generates an L∞-bounded perturbation noise map scaled to ε = 8/255.
 * Returns both the perturbed ImageData and a visualizable amplified noise ImageData.
 */
export function applyAdversarialPerturbation(
  source: ImageData,
  attack: AttackId,
  amplification: number = 1
): { perturbed: ImageData; noiseMap: ImageData } {
  const { width, height, data } = source;
  const perturbed = new ImageData(new Uint8ClampedArray(data), width, height);
  const noiseMap = new ImageData(width, height);

  if (attack === 'None') {
    for (let i = 0; i < noiseMap.data.length; i += 4) {
      noiseMap.data[i] = 128;
      noiseMap.data[i + 1] = 128;
      noiseMap.data[i + 2] = 128;
      noiseMap.data[i + 3] = 255;
    }
    return { perturbed, noiseMap };
  }

  const eps = 8; // 8/255 in 0..255 scale
  const isPGD = attack === 'PGD';

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      // Deterministic high-frequency structured pattern simulating FGSM/PGD sign(grad)
      const h1 = Math.sin(x * 0.85 + y * 0.45) * Math.cos(y * 0.75 - x * 0.35);
      const h2 = Math.sin((x + y) * 1.3) * (isPGD ? 1.0 : 0.7);
      const signR = h1 + h2 >= 0 ? 1 : -1;
      const signG = Math.cos(x * 0.65 - y * 0.9) >= 0 ? 1 : -1;
      const signB = Math.sin(y * 0.95 + x * 0.55) >= 0 ? 1 : -1;

      const deltaR = signR * eps;
      const deltaG = signG * eps;
      const deltaB = signB * eps;

      perturbed.data[idx] = clamp(data[idx] + deltaR);
      perturbed.data[idx + 1] = clamp(data[idx + 1] + deltaG);
      perturbed.data[idx + 2] = clamp(data[idx + 2] + deltaB);
      perturbed.data[idx + 3] = 255;

      noiseMap.data[idx] = clamp(128 + deltaR * amplification);
      noiseMap.data[idx + 1] = clamp(128 + deltaG * amplification);
      noiseMap.data[idx + 2] = clamp(128 + deltaB * amplification);
      noiseMap.data[idx + 3] = 255;
    }
  }

  return { perturbed, noiseMap };
}

/**
 * Applies the selected lightweight preprocessing defense on HTML5 Canvas ImageData.
 */
export async function applyDefenseFilter(
  source: ImageData,
  defense: ConcreteDefenseId | 'None'
): Promise<ImageData> {
  if (defense === 'None') {
    return new ImageData(new Uint8ClampedArray(source.data), source.width, source.height);
  }
  if (defense === 'Gaussian') {
    return applyGaussian3x3(source);
  }
  if (defense === 'BitDepth') {
    return applyBitDepth4Bit(source);
  }
  if (defense === 'JPEG') {
    return applyJpegCompression(source, 0.5);
  }
  return source;
}

function applyGaussian3x3(source: ImageData): ImageData {
  const { width, height, data } = source;
  const output = new ImageData(width, height);
  // 3x3 Gaussian kernel (sigma = 1.0), normalized sum = 16
  // [1, 2, 1, 2, 4, 2, 1, 2, 1] / 16
  const kernel = [1, 2, 1, 2, 4, 2, 1, 2, 1];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let kIdx = 0;

      for (let ky = -1; ky <= 1; ky++) {
        const sy = Math.min(height - 1, Math.max(0, y + ky));
        for (let kx = -1; kx <= 1; kx++) {
          const sx = Math.min(width - 1, Math.max(0, x + kx));
          const sIdx = (sy * width + sx) * 4;
          const weight = kernel[kIdx++];
          r += data[sIdx] * weight;
          g += data[sIdx + 1] * weight;
          b += data[sIdx + 2] * weight;
        }
      }

      const outIdx = (y * width + x) * 4;
      output.data[outIdx] = r >> 4;
      output.data[outIdx + 1] = g >> 4;
      output.data[outIdx + 2] = b >> 4;
      output.data[outIdx + 3] = 255;
    }
  }

  return output;
}

function applyBitDepth4Bit(source: ImageData): ImageData {
  const { width, height, data } = source;
  const output = new ImageData(width, height);
  // 4-bit quantization: 16 levels per channel (step = 17)
  for (let i = 0; i < data.length; i += 4) {
    output.data[i] = Math.round((data[i] >> 4) * 17);
    output.data[i + 1] = Math.round((data[i + 1] >> 4) * 17);
    output.data[i + 2] = Math.round((data[i + 2] >> 4) * 17);
    output.data[i + 3] = 255;
  }
  return output;
}

function applyJpegCompression(source: ImageData, quality: number): Promise<ImageData> {
  return new Promise((resolve) => {
    const canvas = document.createElement('canvas');
    canvas.width = source.width;
    canvas.height = source.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      resolve(source);
      return;
    }
    ctx.putImageData(source, 0, 0);
    const dataUrl = canvas.toDataURL('image/jpeg', quality);
    const img = new Image();
    img.onload = () => {
      ctx.drawImage(img, 0, 0);
      resolve(ctx.getImageData(0, 0, source.width, source.height));
    };
    img.onerror = () => resolve(source);
    img.src = dataUrl;
  });
}

function clamp(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}
