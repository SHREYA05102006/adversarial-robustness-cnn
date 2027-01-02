import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Cpu,
  Eye,
  EyeOff,
  Loader2,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react';
import {
  ATTACKS,
  type AttackId,
  DEFENSES,
  type DefenseModeId,
  MODELS,
  type ModelId,
  SAMPLE_IMAGES,
} from '../data/experimentData';
import {
  type PipelineRunResponse,
  runDefensePipeline,
} from '../services/apiClient';
import {
  applyAdversarialPerturbation,
  applyDefenseFilter,
  getTelemetry,
} from '../services/defenseEngine';
import { drawSampleImage } from '../utils/sampleImages';

export const SimulatorTab: React.FC = () => {
  const [selectedSample, setSelectedSample] = useState<string>('airplane');
  const [customImageUrl, setCustomImageUrl] = useState<string | null>(null);

  const [model, setModel] = useState<ModelId>('ShuffleNetV2');
  const [attack, setAttack] = useState<AttackId>('PGD');
  const [defenseMode, setDefenseMode] = useState<DefenseModeId>('Adaptive');

  const [showNoiseMap, setShowNoiseMap] = useState<boolean>(false);
  const [noiseAmplification, setNoiseAmplification] = useState<number>(10);

  const [pipelineResult, setPipelineResult] = useState<PipelineRunResponse | null>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);

  const originalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const perturbedCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const defendedCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const noiseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const trueClass =
    customImageUrl !== null
      ? 'Uploaded Image'
      : SAMPLE_IMAGES.find((s) => s.id === selectedSample)?.cifarClass || 'Airplane';

  const telemetry = getTelemetry(model, attack, defenseMode, trueClass);

  // Render pipeline whenever inputs change
  useEffect(() => {
    let cancelled = false;

    const runPipeline = async () => {
      const origCanvas = originalCanvasRef.current;
      const pertCanvas = perturbedCanvasRef.current;
      const defCanvas = defendedCanvasRef.current;
      const noiseCanvas = noiseCanvasRef.current;
      if (!origCanvas || !pertCanvas || !defCanvas) return;

      const origCtx = origCanvas.getContext('2d');
      const pertCtx = pertCanvas.getContext('2d');
      const defCtx = defCanvas.getContext('2d');
      if (!origCtx || !pertCtx || !defCtx) return;

      // 1. Draw Original 224x224
      if (customImageUrl) {
        await new Promise<void>((resolve) => {
          const img = new Image();
          img.onload = () => {
            // Center-crop to 224x224
            const size = Math.min(img.width, img.height);
            const sx = (img.width - size) / 2;
            const sy = (img.height - size) / 2;
            origCtx.clearRect(0, 0, 224, 224);
            origCtx.drawImage(img, sx, sy, size, size, 0, 0, 224, 224);
            resolve();
          };
          img.onerror = () => resolve();
          img.src = customImageUrl;
        });
      } else {
        try {
          await drawSampleImage(origCanvas, selectedSample);
        } catch (err) {
          if (!cancelled) {
            setPredictionError(
              err instanceof Error ? err.message : `Failed to load sample ${selectedSample}.`
            );
          }
          return;
        }
      }

      if (cancelled) return;

      const origData = origCtx.getImageData(0, 0, 224, 224);

      // 2. Apply Adversarial Perturbation
      const { perturbed, noiseMap } = applyAdversarialPerturbation(
        origData,
        attack,
        noiseAmplification
      );
      pertCtx.putImageData(perturbed, 0, 0);

      if (noiseCanvas && showNoiseMap) {
        const nCtx = noiseCanvas.getContext('2d');
        if (nCtx) nCtx.putImageData(noiseMap, 0, 0);
      }

      // 3. Apply Lightweight Defense
      const defendedData = await applyDefenseFilter(perturbed, telemetry.resolvedDefense);
      if (cancelled) return;
      defCtx.putImageData(defendedData, 0, 0);

      // 4. Run full live PyTorch pipeline (clean -> attack -> defense -> defended prediction)
      setPipelineResult(null);
      setPredictionError(null);
      setIsPredicting(true);

      origCanvas.toBlob(async (blob) => {
        if (cancelled) return;
        if (!blob) {
          setIsPredicting(false);
          setPredictionError('Failed to export canvas image for inference.');
          return;
        }
        try {
          const labelArg = customImageUrl === null ? trueClass.toLowerCase() : undefined;
          const result = await runDefensePipeline(
            model,
            blob,
            attack,
            defenseMode,
            labelArg,
            `${selectedSample}.png`
          );
          if (cancelled) return;
          setPipelineResult(result);

          const drawBase64ToCanvas = (b64: string, ctx: CanvasRenderingContext2D) =>
            new Promise<void>((resolve) => {
              const img = new Image();
              img.onload = () => {
                if (!cancelled) {
                  ctx.clearRect(0, 0, 224, 224);
                  ctx.drawImage(img, 0, 0, 224, 224);
                }
                resolve();
              };
              img.onerror = () => resolve();
              img.src = b64;
            });

          if (result.adversarial_image_base64) {
            await drawBase64ToCanvas(result.adversarial_image_base64, pertCtx);
            if (noiseCanvas && showNoiseMap) {
              const nCtx = noiseCanvas.getContext('2d');
              if (nCtx) {
                const pertData = pertCtx.getImageData(0, 0, 224, 224);
                const diffImg = nCtx.createImageData(224, 224);
                for (let i = 0; i < origData.data.length; i += 4) {
                  diffImg.data[i] = Math.min(255, Math.max(0, 128 + (pertData.data[i] - origData.data[i]) * noiseAmplification));
                  diffImg.data[i + 1] = Math.min(255, Math.max(0, 128 + (pertData.data[i + 1] - origData.data[i + 1]) * noiseAmplification));
                  diffImg.data[i + 2] = Math.min(255, Math.max(0, 128 + (pertData.data[i + 2] - origData.data[i + 2]) * noiseAmplification));
                  diffImg.data[i + 3] = 255;
                }
                nCtx.putImageData(diffImg, 0, 0);
              }
            }
          }
          await drawBase64ToCanvas(result.defended_image_base64, defCtx);
        } catch (err) {
          if (!cancelled) {
            setPredictionError(err instanceof Error ? err.message : 'Pipeline failed.');
          }
        } finally {
          if (!cancelled) {
            setIsPredicting(false);
          }
        }
      }, 'image/png');
    };

    runPipeline();
    return () => {
      cancelled = true;
    };
  }, [
    selectedSample,
    customImageUrl,
    attack,
    model,
    defenseMode,
    noiseAmplification,
    showNoiseMap,
    telemetry.resolvedDefense,
  ]);

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setCustomImageUrl(url);
  };

  return (
    <div className="space-y-6">
      {/* Top Controls & Image Selector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Controls Panel */}
        <div className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 space-y-5 shadow-sm">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-cyan-500" />
              Simulation Controls
            </h2>
            <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
              224×224 RGB
            </span>
          </div>

          {/* Image Selector */}
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
              Input Sample (CIFAR-10 Classes)
            </label>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_IMAGES.map((sample) => {
                const active = customImageUrl === null && selectedSample === sample.id;
                return (
                  <button
                    key={sample.id}
                    onClick={() => {
                      setCustomImageUrl(null);
                      setSelectedSample(sample.id);
                    }}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all border ${
                      active
                        ? 'bg-cyan-500/15 border-cyan-500 text-cyan-600 dark:text-cyan-300'
                        : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                    }`}
                  >
                    {sample.label}
                  </button>
                );
              })}
              <button
                onClick={() => fileInputRef.current?.click()}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all border flex items-center gap-1.5 ${
                  customImageUrl !== null
                    ? 'bg-indigo-500/15 border-indigo-500 text-indigo-600 dark:text-indigo-300'
                    : 'border-dashed border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Image
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleUpload}
                className="hidden"
              />
            </div>
          </div>

          {/* Target CNN */}
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
              Target Lightweight CNN
            </label>
            <div className="grid grid-cols-3 gap-2">
              {(Object.keys(MODELS) as ModelId[]).map((mId) => (
                <button
                  key={mId}
                  onClick={() => setModel(mId)}
                  className={`px-2.5 py-2 rounded-lg text-xs font-medium border transition-all text-center ${
                    model === mId
                      ? 'bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 border-slate-900 dark:border-slate-100'
                      : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                  }`}
                >
                  {mId}
                </button>
              ))}
            </div>
          </div>

          {/* Adversarial Attack */}
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
              Adversarial Attack
            </label>
            <div className="grid grid-cols-1 gap-2">
              {(Object.keys(ATTACKS) as AttackId[]).map((aId) => (
                <button
                  key={aId}
                  onClick={() => setAttack(aId)}
                  className={`px-3 py-2 rounded-lg text-xs font-medium border transition-all flex items-center justify-between ${
                    attack === aId
                      ? aId === 'None'
                        ? 'bg-emerald-500/15 border-emerald-500 text-emerald-700 dark:text-emerald-300'
                        : 'bg-rose-500/15 border-rose-500 text-rose-700 dark:text-rose-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                  }`}
                >
                  <span>{ATTACKS[aId].name}</span>
                  <span className="font-mono text-[11px] opacity-80">
                    {ATTACKS[aId].epsilonLabel}
                  </span>
                </button>
              ))}
            </div>
          </div>

          {/* Defense Mode */}
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
              Preprocessing Defense Mode
            </label>
            <div className="grid grid-cols-1 gap-1.5">
              {(
                [
                  { id: 'Adaptive', label: 'Adaptive Auto-Select (Recommended)', badge: 'AUTO' },
                  { id: 'None', label: 'None (Undefended)', badge: '0 ms' },
                  { id: 'Gaussian', label: DEFENSES.Gaussian.name, badge: '1.24 ms' },
                  { id: 'JPEG', label: DEFENSES.JPEG.name, badge: '3.46 ms' },
                  { id: 'BitDepth', label: DEFENSES.BitDepth.name, badge: '0.06 ms' },
                ] as { id: DefenseModeId; label: string; badge: string }[]
              ).map((item) => (
                <button
                  key={item.id}
                  onClick={() => setDefenseMode(item.id)}
                  className={`px-3 py-2 rounded-lg text-xs font-medium border transition-all flex items-center justify-between ${
                    defenseMode === item.id
                      ? item.id === 'Adaptive'
                        ? 'bg-cyan-500/15 border-cyan-500 text-cyan-700 dark:text-cyan-300'
                        : 'bg-indigo-500/15 border-indigo-500 text-indigo-700 dark:text-indigo-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                  }`}
                >
                  <span className="flex items-center gap-1.5">
                    {item.id === 'Adaptive' && <Sparkles className="w-3.5 h-3.5 text-cyan-500" />}
                    {item.label}
                  </span>
                  <span className="font-mono text-[11px] opacity-75">{item.badge}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: 3-Stage Canvas Pipeline + Telemetry */}
        <div className="lg:col-span-7 space-y-6">
          {/* 3-Stage Visual Pipeline */}
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-500" />
                Real-Time PyTorch Defense Pipeline
              </h2>
              <button
                onClick={() => setShowNoiseMap(!showNoiseMap)}
                className="text-xs font-medium px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center gap-1.5 text-slate-600 dark:text-slate-300"
              >
                {showNoiseMap ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                {showNoiseMap ? 'Hide Noise Map' : 'View Perturbation Map'}
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {/* Stage 1: Original */}
              <div className="flex flex-col items-center">
                <div className="w-full aspect-square max-w-[224px] rounded-lg overflow-hidden border-2 border-emerald-500/40 bg-slate-950">
                  <canvas ref={originalCanvasRef} width={224} height={224} className="w-full h-full [image-rendering:pixelated]" />
                </div>
                <span className="mt-2 text-xs font-semibold text-emerald-600 dark:text-emerald-400">
                  1. Original Clean
                </span>
                <span className="text-[11px] font-mono text-slate-500">{trueClass}</span>
              </div>

              {/* Stage 2: Adversarial Perturbed */}
              <div className="flex flex-col items-center">
                <div className="w-full aspect-square max-w-[224px] rounded-lg overflow-hidden border-2 border-rose-500/40 bg-slate-950">
                  <canvas ref={perturbedCanvasRef} width={224} height={224} className="w-full h-full [image-rendering:pixelated]" />
                </div>
                <span className="mt-2 text-xs font-semibold text-rose-600 dark:text-rose-400">
                  2. Adversarial ({ATTACKS[attack].shortName})
                </span>
                <span className="text-[11px] font-mono text-slate-500">
                  {ATTACKS[attack].epsilonLabel}
                </span>
              </div>

              {/* Stage 3: Defended */}
              <div className="flex flex-col items-center">
                <div className="w-full aspect-square max-w-[224px] rounded-lg overflow-hidden border-2 border-cyan-500/50 bg-slate-950">
                  <canvas ref={defendedCanvasRef} width={224} height={224} className="w-full h-full [image-rendering:pixelated]" />
                </div>
                <span className="mt-2 text-xs font-semibold text-cyan-600 dark:text-cyan-400">
                  3. Defended Output
                </span>
                <span className="text-[11px] font-mono text-slate-500">
                  {telemetry.resolvedDefense === 'None'
                    ? 'No Defense'
                    : DEFENSES[telemetry.resolvedDefense].shortName}
                </span>
              </div>
            </div>

            {/* Optional Noise Map + Amplification Slider */}
            {showNoiseMap && (
              <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row items-center gap-4">
                <div className="w-28 h-28 rounded-lg overflow-hidden border border-slate-300 dark:border-slate-700 shrink-0 bg-slate-900">
                  <canvas ref={noiseCanvasRef} width={224} height={224} className="w-full h-full" />
                </div>
                <div className="flex-1 w-full space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-700 dark:text-slate-300">
                      Perturbation Noise Map (Centered at 128)
                    </span>
                    <span className="font-mono text-cyan-600 dark:text-cyan-400">
                      ×{noiseAmplification} amplification
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={15}
                    value={noiseAmplification}
                    onChange={(e) => setNoiseAmplification(Number(e.target.value))}
                    className="w-full accent-cyan-500"
                  />
                  <p className="text-[11px] text-slate-500">
                    Visualizes the L∞-bounded perturbation δ (ε = 8/255). At ×1, perturbations are
                    nearly imperceptible to the human eye.
                  </p>
                </div>
              </div>
            )}
          </div>

          {/* Adaptive Decision & Telemetry Card */}
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {telemetry.isAdaptive ? (
                  <Sparkles className="w-4 h-4 text-cyan-500" />
                ) : telemetry.resolvedDefense === 'None' && attack !== 'None' ? (
                  <ShieldAlert className="w-4 h-4 text-rose-500" />
                ) : (
                  <ShieldCheck className="w-4 h-4 text-emerald-500" />
                )}
                <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                  Adaptive Decision & Telemetry
                </h3>
              </div>

              {telemetry.isAdaptive && (
                <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30">
                  Auto-Selected:{' '}
                  {telemetry.resolvedDefense === 'None'
                    ? 'Bypass (Clean)'
                    : DEFENSES[telemetry.resolvedDefense].shortName}
                </span>
              )}
            </div>

            {/* KPI Row */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  Recorded Test Acc
                </div>
                <div
                  className={`text-lg font-mono font-bold mt-0.5 ${
                    telemetry.benchmarkAccuracy >= 80
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : telemetry.benchmarkAccuracy >= 25
                      ? 'text-cyan-600 dark:text-cyan-400'
                      : 'text-rose-600 dark:text-rose-400'
                  }`}
                >
                  {telemetry.benchmarkAccuracy.toFixed(2)}%
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  Val Acc (Selection)
                </div>
                <div className="text-lg font-mono font-bold mt-0.5 text-slate-700 dark:text-slate-200">
                  {telemetry.validationAccuracy !== null
                    ? `${telemetry.validationAccuracy.toFixed(2)}%`
                    : 'Pending'}
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                  <Zap className="w-3 h-3 text-amber-500" />
                  Defense Latency
                </div>
                <div className="text-lg font-mono font-bold mt-0.5 text-slate-800 dark:text-slate-100">
                  {telemetry.latencyMs.toFixed(4)} ms
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                  <Cpu className="w-3 h-3 text-indigo-500" />
                  Per-Image Recovery
                </div>
                <div className="text-xs font-mono font-bold mt-1 text-slate-800 dark:text-slate-100">
                  {(() => {
                    if (attack === 'None') return 'Not applicable';
                    if (
                      customImageUrl !== null ||
                      !pipelineResult ||
                      !pipelineResult.adversarial_prediction
                    ) {
                      return 'Unavailable';
                    }
                    const gt = trueClass.toLowerCase();
                    const advOk =
                      pipelineResult.adversarial_prediction.predicted_class.toLowerCase() === gt;
                    const defOk =
                      pipelineResult.defended_prediction.predicted_class.toLowerCase() === gt;
                    if (!advOk && defOk) return 'Recovered after attack';
                    if (advOk && defOk) return 'Correct prediction maintained';
                    return 'Not recovered';
                  })()}
                </div>
              </div>
            </div>

            {/* Simulator Transparency Notice */}
            <div className="p-3 rounded-lg bg-slate-100/80 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-700/50 text-[11px] text-slate-600 dark:text-slate-400 space-y-1">
              <div className="font-semibold text-slate-700 dark:text-slate-300">
                Simulation Transparency
              </div>
              <p>
                • <strong>Live PyTorch Pipeline:</strong> Clean prediction, FGSM/PGD attacks, and
                preprocessing defenses (Gaussian, JPEG, Bit-Depth) are executed live by PyTorch on
                the backend, separate from historical CIFAR-10 benchmarks above.
              </p>
              <p>
                • <strong>Defenses &amp; Benchmarks:</strong> Live attacks and preprocessing defenses
                are executed by the PyTorch backend. Recorded CIFAR-10 benchmark results are separate
                experimental measurements.
              </p>
            </div>

            {/* Live PyTorch Pipeline Results */}
            <div className="space-y-2.5 pt-2 border-t border-slate-200 dark:border-slate-800">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-200 flex items-center gap-1.5">
                  <Server className="w-3.5 h-3.5 text-emerald-500" />
                  Live PyTorch Pipeline ({model})
                </div>
                {pipelineResult && (
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30">
                      live defense: {pipelineResult.defense_latency_ms.toFixed(2)} ms
                    </span>
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                      device: {pipelineResult.device}
                    </span>
                  </div>
                )}
              </div>

              {isPredicting && (
                <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 py-2">
                  <Loader2 className="w-4 h-4 animate-spin text-cyan-500" />
                  Running PyTorch pipeline ({attack} → {defenseMode}) on {model}...
                </div>
              )}

              {predictionError && !isPredicting && (
                <div className="flex items-start gap-2 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-700 dark:text-rose-300">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{predictionError}</span>
                </div>
              )}

              {pipelineResult && !isPredicting && (
                <div className="space-y-2.5">
                  <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 flex flex-wrap gap-3">
                    <span>
                      Label: <strong className="capitalize">{pipelineResult.label_used}</strong> (
                      {pipelineResult.label_source})
                    </span>
                    <span>Resolved Defense: {pipelineResult.resolved_defense}</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    <div className="bg-slate-50 dark:bg-slate-800/60 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700/60">
                      <div className="text-[11px] text-slate-500 dark:text-slate-400">
                        1. Clean
                      </div>
                      <div className="text-xs font-mono font-bold text-emerald-600 dark:text-emerald-400 capitalize mt-0.5">
                        {pipelineResult.clean_prediction.predicted_class} (
                        {(pipelineResult.clean_prediction.confidence * 100).toFixed(1)}%)
                      </div>
                    </div>
                    <div className="bg-slate-50 dark:bg-slate-800/60 px-3 py-2 rounded-lg border border-rose-500/30">
                      <div className="text-[11px] text-slate-500 dark:text-slate-400">
                        2. Adversarial ({pipelineResult.attack})
                      </div>
                      <div className="text-xs font-mono font-bold text-rose-600 dark:text-rose-400 capitalize mt-0.5">
                        {pipelineResult.adversarial_prediction
                          ? `${pipelineResult.adversarial_prediction.predicted_class} (${(
                              pipelineResult.adversarial_prediction.confidence * 100
                            ).toFixed(1)}%)`
                          : 'Bypassed'}
                      </div>
                    </div>
                    <div className="bg-slate-50 dark:bg-slate-800/60 px-3 py-2 rounded-lg border border-cyan-500/30">
                      <div className="text-[11px] text-slate-500 dark:text-slate-400">
                        3. Defended ({pipelineResult.resolved_defense})
                      </div>
                      <div className="text-xs font-mono font-bold text-cyan-600 dark:text-cyan-400 capitalize mt-0.5">
                        {pipelineResult.defended_prediction.predicted_class} (
                        {(pipelineResult.defended_prediction.confidence * 100).toFixed(1)}%)
                      </div>
                    </div>
                  </div>
                  {Object.entries(pipelineResult.defended_prediction.probabilities)
                    .sort(([, a], [, b]) => b - a)
                    .slice(0, 3)
                    .map(([label, prob]) => {
                      const pct = prob * 100;
                      const isMatch =
                        customImageUrl === null &&
                        label.toLowerCase() === trueClass.toLowerCase();
                      return (
                        <div key={label} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span
                              className={`font-medium capitalize ${
                                isMatch
                                  ? 'text-emerald-600 dark:text-emerald-400'
                                  : 'text-slate-600 dark:text-slate-400'
                              }`}
                            >
                              {label} {isMatch && '(Ground Truth)'}
                            </span>
                            <span className="font-mono text-slate-700 dark:text-slate-300">
                              {pct.toFixed(2)}%
                            </span>
                          </div>
                          <div className="w-full h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all duration-300 ${
                                isMatch ? 'bg-emerald-500' : 'bg-cyan-500/80'
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
