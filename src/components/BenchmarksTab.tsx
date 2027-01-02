import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, BarChart3, CheckCircle2, Shield } from 'lucide-react';
import {
  ADAPTIVE_SELECTION,
  CLEAN_ACCURACY,
  DEFENSE_ACCURACY,
  DEFENSES,
  EXPERIMENT_CONFIG,
  MODEL_LIST,
  type ModelId,
  UNDEFENDED_ACCURACY,
  VALIDATION_DEFENSE_ACCURACY,
} from '../data/experimentData';

export const BenchmarksTab: React.FC = () => {
  const [selectedAttack, setSelectedAttack] = useState<'FGSM' | 'PGD'>('PGD');

  const cleanVsAttackedData = MODEL_LIST.map((m) => ({
    model: m.name,
    Clean: CLEAN_ACCURACY[m.id],
    FGSM: UNDEFENDED_ACCURACY.FGSM[m.id],
    PGD: UNDEFENDED_ACCURACY.PGD[m.id],
  }));

  const defenseRecoveryData = MODEL_LIST.map((m) => ({
    model: m.name,
    Undefended: UNDEFENDED_ACCURACY[selectedAttack][m.id],
    Gaussian: DEFENSE_ACCURACY[selectedAttack][m.id].Gaussian,
    JPEG: DEFENSE_ACCURACY[selectedAttack][m.id].JPEG,
    'Bit-Depth': DEFENSE_ACCURACY[selectedAttack][m.id].BitDepth,
  }));

  const matrixRows: {
    model: ModelId;
    attack: 'FGSM' | 'PGD';
    selectedDefense: string;
    valAccuracy: number | null;
    undefended: number;
    defended: number;
    gain: number;
  }[] = [];

  (['MobileNetV2', 'ShuffleNetV2', 'SqueezeNet'] as ModelId[]).forEach((mId) => {
    (['FGSM', 'PGD'] as const).forEach((atk) => {
      const sel = ADAPTIVE_SELECTION[atk][mId];
      const valAcc = VALIDATION_DEFENSE_ACCURACY[atk][mId][sel];
      const undef = UNDEFENDED_ACCURACY[atk][mId];
      const def = DEFENSE_ACCURACY[atk][mId][sel];
      matrixRows.push({
        model: mId,
        attack: atk,
        selectedDefense: DEFENSES[sel].shortName,
        valAccuracy: valAcc,
        undefended: undef,
        defended: def,
        gain: Number((def - undef).toFixed(2)),
      });
    });
  });

  return (
    <div className="space-y-6">
      {/* Configurable PGD Research Warning */}
      {EXPERIMENT_CONFIG.pgdResearchWarning.enabled && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-200">
          <div className="font-semibold flex items-center gap-2 mb-1.5">
            <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            {EXPERIMENT_CONFIG.pgdResearchWarning.title}
          </div>
          <ul className="list-disc pl-5 space-y-1 opacity-90">
            {EXPERIMENT_CONFIG.pgdResearchWarning.points.map((pt) => (
              <li key={pt}>{pt}</li>
            ))}
          </ul>
        </div>
      )}
      {/* Dataset & Training Summary Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
        {[
          { label: 'Dataset', value: EXPERIMENT_CONFIG.dataset.name },
          { label: 'Train / Val / Test', value: '45k / 5k / 10k' },
          { label: 'Resolution', value: EXPERIMENT_CONFIG.dataset.inputResolution },
          { label: 'Optimizer', value: EXPERIMENT_CONFIG.dataset.optimizer },
          { label: 'Learning Rate', value: EXPERIMENT_CONFIG.dataset.learningRate },
          { label: 'Epochs', value: String(EXPERIMENT_CONFIG.dataset.epochs) },
        ].map((item) => (
          <div
            key={item.label}
            className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 p-3"
          >
            <div className="text-[11px] text-slate-500 dark:text-slate-400">{item.label}</div>
            <div className="text-sm font-mono font-semibold text-slate-800 dark:text-slate-100 mt-0.5">
              {item.value}
            </div>
          </div>
        ))}
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Clean vs Attacked Accuracy */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2 mb-1">
            <BarChart3 className="w-4 h-4 text-emerald-500" />
            Clean vs. Undefended Attack Accuracy (%)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Standard lightweight CNNs collapse to 0.00% under PGD-10 without defense.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cleanVsAttackedData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="model" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Clean" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="FGSM" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PGD" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Defense Recovery Comparison */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
            <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
              <Shield className="w-4 h-4 text-cyan-500" />
              Defense Recovery Comparison (%)
            </h3>
            <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-700 p-0.5 bg-slate-100 dark:bg-slate-800">
              {(['FGSM', 'PGD'] as const).map((atk) => (
                <button
                  key={atk}
                  onClick={() => setSelectedAttack(atk)}
                  className={`px-3 py-1 rounded-md text-xs font-medium transition-all ${
                    selectedAttack === atk
                      ? 'bg-cyan-500 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-300 hover:text-slate-900'
                  }`}
                >
                  {atk}
                </button>
              ))}
            </div>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Comparing Undefended vs. Gaussian, JPEG (Q=50), and Bit-Depth (4-bit) under {selectedAttack}.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={defenseRecoveryData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="model" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                <YAxis domain={[0, 75]} tick={{ fontSize: 12, fill: '#94a3b8' }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Undefended" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Gaussian" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="JPEG" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Bit-Depth" fill="#94a3b8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Adaptive Selection Matrix */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2 mb-1">
          <CheckCircle2 className="w-4 h-4 text-cyan-500" />
          Validation-Selected Adaptive Defense Matrix
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
          Optimal lightweight defense locked per (CNN, Attack) pair using the 5,000-image validation split.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-xs uppercase text-slate-500 dark:text-slate-400">
                <th className="py-2.5 px-3">Target CNN</th>
                <th className="py-2.5 px-3">Attack</th>
                <th className="py-2.5 px-3">Selected Defense</th>
                <th className="py-2.5 px-3 text-right">Val Acc (Selection)</th>
                <th className="py-2.5 px-3 text-right">Undefended Test</th>
                <th className="py-2.5 px-3 text-right">Defended Test</th>
                <th className="py-2.5 px-3 text-right">Test Gain</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
              {matrixRows.map((row) => (
                <tr
                  key={`${row.model}-${row.attack}`}
                  className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors"
                >
                  <td className="py-2.5 px-3 font-medium text-slate-800 dark:text-slate-200">
                    {row.model}
                  </td>
                  <td className="py-2.5 px-3">
                    <span className="font-mono text-xs px-2 py-0.5 rounded bg-rose-500/10 text-rose-600 dark:text-rose-400 border border-rose-500/20">
                      {row.attack}
                    </span>
                  </td>
                  <td className="py-2.5 px-3">
                    <span className="font-mono text-xs px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30">
                      {row.selectedDefense}
                    </span>
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-slate-500 dark:text-slate-400">
                    {row.valAccuracy !== null ? `${row.valAccuracy.toFixed(2)}%` : 'Pending'}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-rose-600 dark:text-rose-400">
                    {row.undefended.toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                    {row.defended.toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono font-semibold text-cyan-600 dark:text-cyan-400">
                    +{row.gain.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
