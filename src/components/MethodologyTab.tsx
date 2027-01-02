import React, { useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckSquare,
  ChevronDown,
  ChevronUp,
  Layers,
  Lock,
  Workflow,
} from 'lucide-react';
import { EXPERIMENT_CONFIG, MODEL_LIST } from '../data/experimentData';

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Generate Adversarial Val Set',
    desc: 'Craft FGSM & PGD-10 adversarial examples on the 5,000-image validation split.',
  },
  {
    step: '02',
    title: 'Apply 3 Lightweight Defenses',
    desc: 'Run Gaussian (3×3, σ=1.0), JPEG (Q=50), and Bit-Depth (4-bit) preprocessing.',
  },
  {
    step: '03',
    title: 'Measure Val Accuracy',
    desc: 'Evaluate each defended validation batch per (CNN, Attack) combination.',
  },
  {
    step: '04',
    title: 'Select Best Defense',
    desc: 'Pick argmax validation accuracy defense for each (Model, Attack) pair.',
  },
  {
    step: '05',
    title: 'Lock Selection',
    desc: 'Freeze the adaptive lookup table prior to touching any held-out test data.',
  },
  {
    step: '06',
    title: 'Evaluate Held-Out Test Set',
    desc: 'Report unbiased robustness recovery on the 10,000-image CIFAR-10 test split.',
  },
];

export const MethodologyTab: React.FC = () => {
  const [openAccordion, setOpenAccordion] = useState<string | null>('limitations');

  const toggle = (key: string) => {
    setOpenAccordion(openAccordion === key ? null : key);
  };

  return (
    <div className="space-y-6">
      {/* 6-Step Adaptive Pipeline */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
            <Workflow className="w-4 h-4 text-cyan-500" />
            Validation-Driven Adaptive Selection Pipeline
          </h3>
          <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 flex items-center gap-1.5">
            <Lock className="w-3 h-3" />
            Zero Test-Data Leakage
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {PIPELINE_STEPS.map((item, idx) => (
            <div
              key={item.step}
              className="relative p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-800/50"
            >
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-600 dark:text-cyan-400">
                  STEP {item.step}
                </span>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="w-4 h-4 text-slate-400 hidden lg:block" />
                )}
              </div>
              <h4 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                {item.title}
              </h4>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 leading-relaxed">
                {item.desc}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Architecture & Hyperparameters */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm space-y-3">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-500" />
            Target Lightweight CNN Architectures
          </h3>
          <div className="space-y-3">
            {MODEL_LIST.map((m) => (
              <div
                key={m.id}
                className="p-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40"
              >
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                    {m.name}
                  </span>
                  <span className="text-xs font-mono text-indigo-600 dark:text-indigo-400">
                    {m.keyMechanism}
                  </span>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                  {m.architectureSummary}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm space-y-3">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            Training & Attack Configuration
          </h3>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/50">
              <div className="text-slate-500 dark:text-slate-400">Dataset &amp; Seed</div>
              <div className="font-mono font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {EXPERIMENT_CONFIG.dataset.name} (Seed {EXPERIMENT_CONFIG.dataset.seed})
              </div>
              <div className="font-mono text-[11px] text-slate-500 mt-0.5">
                {EXPERIMENT_CONFIG.dataset.trainSplit} / {EXPERIMENT_CONFIG.dataset.valSplit} /{' '}
                {EXPERIMENT_CONFIG.dataset.testSplit}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/50">
              <div className="text-slate-500 dark:text-slate-400">Preprocessing &amp; Models</div>
              <div className="font-mono font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {EXPERIMENT_CONFIG.dataset.inputResolution}, {EXPERIMENT_CONFIG.dataset.normalization}
              </div>
              <div className="font-mono text-[11px] text-slate-500 mt-0.5">
                {EXPERIMENT_CONFIG.dataset.pretrainedSource}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/50">
              <div className="text-slate-500 dark:text-slate-400">Optimizer &amp; Training</div>
              <div className="font-mono font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                {EXPERIMENT_CONFIG.dataset.optimizer} (lr={EXPERIMENT_CONFIG.dataset.learningRate}, wd={EXPERIMENT_CONFIG.dataset.weightDecay})
              </div>
              <div className="font-mono text-[11px] text-slate-500 mt-0.5">
                Batch size {EXPERIMENT_CONFIG.dataset.batchSize}, {EXPERIMENT_CONFIG.dataset.epochs} epochs
              </div>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/50">
              <div className="text-slate-500 dark:text-slate-400">FGSM &amp; PGD Config</div>
              <div className="font-mono font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
                FGSM: ε = 8/255 | PGD: ε = 8/255, α = 2/255
              </div>
              <div className="font-mono text-[11px] text-slate-500 mt-0.5">
                10 iterations, random start: {EXPERIMENT_CONFIG.dataset.pgdRandomStart ? 'Yes' : 'No'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Limitations & Reproducibility Accordion */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md overflow-hidden shadow-sm">
        <button
          onClick={() => toggle('limitations')}
          className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors"
        >
          <span className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-500" />
            Research Limitations & Reproducibility Checklist
          </span>
          {openAccordion === 'limitations' ? (
            <ChevronUp className="w-4 h-4 text-slate-500" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-500" />
          )}
        </button>

        {openAccordion === 'limitations' && (
          <div className="px-5 pb-5 pt-1 border-t border-slate-200 dark:border-slate-800 grid grid-cols-1 md:grid-cols-2 gap-6 text-xs text-slate-600 dark:text-slate-300">
            <div className="space-y-2">
              <h4 className="font-semibold text-slate-800 dark:text-slate-100 uppercase tracking-wider text-[11px]">
                Current Scope & Limitations
              </h4>
              <ul className="list-disc pl-4 space-y-1.5">
                <li>
                  <strong>CIFAR-10 Scope:</strong> Upscaled to 224×224; generalization to
                  ImageNet-scale or high-resolution medical/autonomous datasets requires further
                  validation.
                </li>
                <li>
                  <strong>Adaptive-Attack Generalization:</strong> Non-differentiable preprocessing
                  (JPEG, Bit-Depth) may be bypassed by BPDA/EOT-aware white-box attackers.
                </li>
                <li>
                  <strong>PGD / Adaptive Evaluation Variance:</strong> PGD uses random
                  initialization (random start), causing slight variance in defended accuracy across
                  notebook evaluation stages. A final seed-locked verification rerun is required.
                </li>
              </ul>
            </div>

            <div className="space-y-2">
              <h4 className="font-semibold text-slate-800 dark:text-slate-100 uppercase tracking-wider text-[11px]">
                PGD Verification Rerun Checklist
              </h4>
              <ul className="space-y-1.5">
                {[
                  'Lock random seeds across PyTorch, NumPy, and CUDA deterministic ops.',
                  'Verify 45k / 5k / 10k split indices are identical across all 3 CNNs.',
                  'Re-run PGD-10 (ε=8/255, α=2/255) and update src/data/experimentData.ts.',
                  'Set showPreliminaryBanner: false in experimentData.ts once verified.',
                ].map((item) => (
                  <li key={item} className="flex items-start gap-2">
                    <CheckSquare className="w-3.5 h-3.5 text-cyan-500 shrink-0 mt-0.5" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
