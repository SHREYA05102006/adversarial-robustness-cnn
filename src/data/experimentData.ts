export type ModelId = 'MobileNetV2' | 'ShuffleNetV2' | 'SqueezeNet';
export type AttackId = 'None' | 'FGSM' | 'PGD';
export type ConcreteDefenseId = 'Gaussian' | 'JPEG' | 'BitDepth';
export type DefenseModeId = 'None' | ConcreteDefenseId | 'Adaptive';

export interface ModelSpec {
  id: ModelId;
  name: string;
  params: number;
  sizeMB: number;
  architectureSummary: string;
  keyMechanism: string;
}

export interface DefenseSpec {
  id: ConcreteDefenseId;
  name: string;
  shortName: string;
  latencyMs: number;
  paramsLabel: string;
  description: string;
}

export interface AttackSpec {
  id: AttackId;
  name: string;
  shortName: string;
  epsilonLabel: string;
  description: string;
}

export interface SampleImageSpec {
  id: string;
  label: string;
  cifarClass: string;
  accentColor: string;
}

export const EXPERIMENT_CONFIG = {
  projectTitle: 'Adversarial Robustness Amplification in CNNs Through Adaptive Lightweight Defense Mechanism',
  shortTitle: 'Adaptive Lightweight Defense Lab',
  showPreliminaryBanner: true,
  preliminaryBannerText: 'Preliminary Results — Pending Final Seed-Locked Rerun',
  dataset: {
    name: 'CIFAR-10',
    trainSplit: '45,000',
    valSplit: '5,000',
    testSplit: '10,000',
    seed: 42,
    inputResolution: '224 × 224',
    normalization: 'ImageNet (mean/std)',
    pretrainedSource: 'torchvision (ImageNet pretrained)',
    optimizer: 'AdamW',
    learningRate: '0.0001',
    weightDecay: '0.0001',
    batchSize: 64,
    epochs: 5,
    pgdRandomStart: true,
  },
  pgdResearchWarning: {
    enabled: true,
    title: 'PGD Evaluation & Reproducibility Notice',
    points: [
      'Direct undefended PGD-10 accuracy was recorded as 0.00% across all three models.',
      'PGD defended results vary slightly across notebook evaluation stages due to PGD random initialization (random start).',
      'Final seed-locked verification rerun is pending.',
    ],
  },
};

export const MODELS: Record<ModelId, ModelSpec> = {
  MobileNetV2: {
    id: 'MobileNetV2',
    name: 'MobileNetV2',
    params: 2236682,
    sizeMB: 8.66,
    architectureSummary: 'Inverted residuals & linear bottlenecks with depthwise separable convolutions.',
    keyMechanism: 'Inverted Residuals + Depthwise Separable Convs',
  },
  ShuffleNetV2: {
    id: 'ShuffleNetV2',
    name: 'ShuffleNetV2',
    params: 1263854,
    sizeMB: 4.88,
    architectureSummary: 'Channel split and channel shuffle operations for memory-efficient feature reuse.',
    keyMechanism: 'Channel Split & Channel Shuffle',
  },
  SqueezeNet: {
    id: 'SqueezeNet',
    name: 'SqueezeNet',
    params: 727626,
    sizeMB: 2.78,
    architectureSummary: 'Fire modules combining 1×1 squeeze layers with 1×1 and 3×3 expand layers.',
    keyMechanism: 'Fire Modules (1×1 Squeeze + 1×1/3×3 Expand)',
  },
};

export const MODEL_LIST: ModelSpec[] = [
  MODELS.MobileNetV2,
  MODELS.ShuffleNetV2,
  MODELS.SqueezeNet,
];

export const DEFENSES: Record<ConcreteDefenseId, DefenseSpec> = {
  Gaussian: {
    id: 'Gaussian',
    name: 'Gaussian Denoising (3×3, σ=1.0)',
    shortName: 'Gaussian',
    latencyMs: 1.2429,
    paramsLabel: 'Kernel 3×3, σ = 1.0',
    description: 'Spatial low-pass smoothing that attenuates high-frequency adversarial perturbations.',
  },
  JPEG: {
    id: 'JPEG',
    name: 'JPEG Compression (Quality 50)',
    shortName: 'JPEG (Q=50)',
    latencyMs: 3.4553,
    paramsLabel: 'Quality = 50',
    description: 'Lossy DCT quantization that strips subtle high-frequency L∞ perturbation patterns.',
  },
  BitDepth: {
    id: 'BitDepth',
    name: 'Bit-Depth Reduction (4-bit)',
    shortName: 'Bit-Depth (4-bit)',
    latencyMs: 0.0570,
    paramsLabel: '4-bit (16 levels/ch)',
    description: 'Uniformly quantizes RGB intensities to 16 discrete levels to suppress small-magnitude noise.',
  },
};

export const DEFENSE_LIST: DefenseSpec[] = [
  DEFENSES.BitDepth,
  DEFENSES.Gaussian,
  DEFENSES.JPEG,
];

export const ATTACKS: Record<AttackId, AttackSpec> = {
  None: {
    id: 'None',
    name: 'None (Clean)',
    shortName: 'Clean',
    epsilonLabel: 'ε = 0',
    description: 'Unperturbed clean input image.',
  },
  FGSM: {
    id: 'FGSM',
    name: 'FGSM (ε = 8/255)',
    shortName: 'FGSM',
    epsilonLabel: 'ε = 8/255 (L∞)',
    description: 'Fast Gradient Sign Method single-step L∞ adversarial perturbation.',
  },
  PGD: {
    id: 'PGD',
    name: 'PGD (ε = 8/255, α = 2/255, 10 steps)',
    shortName: 'PGD-10',
    epsilonLabel: 'ε = 8/255, α = 2/255, 10 steps',
    description: 'Projected Gradient Descent iterative L∞ adversarial attack.',
  },
};

// Clean Test Accuracy (%)
export const CLEAN_ACCURACY: Record<ModelId, number> = {
  MobileNetV2: 93.10,
  ShuffleNetV2: 92.53,
  SqueezeNet: 88.53,
};

// Undefended Attack Accuracy (%)
export const UNDEFENDED_ACCURACY: Record<Exclude<AttackId, 'None'>, Record<ModelId, number>> = {
  FGSM: {
    MobileNetV2: 12.36,
    ShuffleNetV2: 15.01,
    SqueezeNet: 11.93,
  },
  PGD: {
    MobileNetV2: 0.00,
    ShuffleNetV2: 0.00,
    SqueezeNet: 0.00,
  },
};

// Defense Accuracy (%)
export const DEFENSE_ACCURACY: Record<
  Exclude<AttackId, 'None'>,
  Record<ModelId, Record<ConcreteDefenseId, number>>
> = {
  FGSM: {
    MobileNetV2: { Gaussian: 34.63, JPEG: 16.20, BitDepth: 11.86 },
    ShuffleNetV2: { Gaussian: 27.57, JPEG: 41.01, BitDepth: 14.19 },
    SqueezeNet: { Gaussian: 4.73, JPEG: 23.07, BitDepth: 13.79 },
  },
  PGD: {
    MobileNetV2: { Gaussian: 47.95, JPEG: 47.75, BitDepth: 0.05 },
    ShuffleNetV2: { Gaussian: 37.98, JPEG: 62.37, BitDepth: 0.06 },
    SqueezeNet: { Gaussian: 7.14, JPEG: 35.61, BitDepth: 0.00 },
  },
};

// Validation Accuracy (%) used for Adaptive Selection (5,000-image val split)
export const VALIDATION_DEFENSE_ACCURACY: Record<
  Exclude<AttackId, 'None'>,
  Record<ModelId, Record<ConcreteDefenseId, number | null>>
> = {
  FGSM: {
    MobileNetV2: { Gaussian: 24.50, JPEG: 16.44, BitDepth: 12.64 },
    ShuffleNetV2: { Gaussian: 31.02, JPEG: 41.74, BitDepth: 13.82 },
    SqueezeNet: { Gaussian: 6.26, JPEG: 23.58, BitDepth: 13.50 },
  },
  PGD: {
    MobileNetV2: { Gaussian: 18.68, JPEG: 47.96, BitDepth: 0.08 },
    ShuffleNetV2: { Gaussian: 16.12, JPEG: 62.00, BitDepth: 0.08 },
    SqueezeNet: { Gaussian: 0.40, JPEG: 35.44, BitDepth: 0.00 },
  },
};

// Validation-selected Adaptive Defense Mapping
export const ADAPTIVE_SELECTION: Record<
  Exclude<AttackId, 'None'>,
  Record<ModelId, ConcreteDefenseId>
> = {
  FGSM: {
    MobileNetV2: 'Gaussian',
    ShuffleNetV2: 'JPEG',
    SqueezeNet: 'JPEG',
  },
  PGD: {
    MobileNetV2: 'JPEG',
    ShuffleNetV2: 'JPEG',
    SqueezeNet: 'JPEG',
  },
};

export const SAMPLE_IMAGES: SampleImageSpec[] = [
  { id: 'airplane', label: 'Airplane', cifarClass: 'Airplane', accentColor: '#38bdf8' },
  { id: 'automobile', label: 'Automobile', cifarClass: 'Automobile', accentColor: '#f59e0b' },
  { id: 'bird', label: 'Bird', cifarClass: 'Bird', accentColor: '#34d399' },
  { id: 'cat', label: 'Cat', cifarClass: 'Cat', accentColor: '#f472b6' },
  { id: 'dog', label: 'Dog', cifarClass: 'Dog', accentColor: '#a78bfa' },
];

export const CIFAR10_CLASSES = [
  'Airplane',
  'Automobile',
  'Bird',
  'Cat',
  'Deer',
  'Dog',
  'Frog',
  'Horse',
  'Ship',
  'Truck',
];
