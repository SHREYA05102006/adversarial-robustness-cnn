import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { Cpu, Gauge, HardDrive, Zap } from 'lucide-react';
import {
  DEFENSE_ACCURACY,
  DEFENSE_LIST,
  DEFENSES,
  MODEL_LIST,
  type ModelId,
} from '../data/experimentData';

export const EfficiencyTab: React.FC = () => {
  const [scatterAttack, setScatterAttack] = useState<'FGSM' | 'PGD'>('PGD');
  const [scatterModel, setScatterModel] = useState<ModelId>('ShuffleNetV2');

  const latencyData = DEFENSE_LIST.map((d) => ({
    name: d.shortName,
    latencyMs: d.latencyMs,
  }));

  const scatterData = DEFENSE_LIST.map((d) => ({
    name: d.shortName,
    latencyMs: d.latencyMs,
    accuracy: DEFENSE_ACCURACY[scatterAttack][scatterModel][d.id],
  }));

  return (
    <div className="space-y-6">
      {/* Model Footprint Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {MODEL_LIST.map((m) => (
          <div
            key={m.id}
            className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm space-y-3"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
                <Cpu className="w-4 h-4 text-cyan-500" />
                {m.name}
              </h3>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-300">
                {m.sizeMB.toFixed(2)} MB
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 pt-1">
              <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Parameters</div>
                <div className="text-sm font-mono font-bold text-slate-800 dark:text-slate-100">
                  {m.params.toLocaleString()}
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/60">
                <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                  <HardDrive className="w-3 h-3" />
                  Footprint
                </div>
                <div className="text-sm font-mono font-bold text-slate-800 dark:text-slate-100">
                  {m.sizeMB} MB
                </div>
              </div>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
              {m.architectureSummary}
            </p>
          </div>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Defense Latency Bar Chart */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2 mb-1">
            <Zap className="w-4 h-4 text-amber-500" />
            Preprocessing Latency per Image (ms)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Measured per-image overhead. Bit-depth reduction is ~60× faster than JPEG compression.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyData} layout="vertical" margin={{ top: 10, right: 20, left: 20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis type="number" tick={{ fontSize: 12, fill: '#94a3b8' }} unit=" ms" />
                <YAxis dataKey="name" type="category" tick={{ fontSize: 12, fill: '#94a3b8' }} width={110} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="latencyMs" name="Latency (ms)" fill="#06b6d4" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Accuracy vs Latency Scatter Plot */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur-md p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
            <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2">
              <Gauge className="w-4 h-4 text-emerald-500" />
              Accuracy vs. Latency Trade-off
            </h3>
            <div className="flex items-center gap-2">
              <select
                value={scatterModel}
                onChange={(e) => setScatterModel(e.target.value as ModelId)}
                className="text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2 py-1 text-slate-700 dark:text-slate-200"
              >
                {MODEL_LIST.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
              <select
                value={scatterAttack}
                onChange={(e) => setScatterAttack(e.target.value as 'FGSM' | 'PGD')}
                className="text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2 py-1 text-slate-700 dark:text-slate-200"
              >
                <option value="FGSM">FGSM</option>
                <option value="PGD">PGD</option>
              </select>
            </div>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Inspecting speed vs. robustness recovery for {scatterModel} under {scatterAttack}.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, left: -10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis
                  type="number"
                  dataKey="latencyMs"
                  name="Latency"
                  unit=" ms"
                  tick={{ fontSize: 12, fill: '#94a3b8' }}
                />
                <YAxis
                  type="number"
                  dataKey="accuracy"
                  name="Accuracy"
                  unit="%"
                  domain={[0, 75]}
                  tick={{ fontSize: 12, fill: '#94a3b8' }}
                />
                <ZAxis range={[120, 120]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                  formatter={(value: unknown, name: unknown) => [
                    name === 'Latency' ? `${Number(value).toFixed(4)} ms` : `${Number(value).toFixed(2)}%`,
                    String(name),
                  ]}
                />
                <Scatter name="Defenses" data={scatterData} fill="#10b981" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap gap-3 mt-2 text-[11px] font-mono text-slate-500 dark:text-slate-400">
            {DEFENSE_LIST.map((d) => (
              <span key={d.id}>
                • {d.shortName}: {DEFENSES[d.id].latencyMs.toFixed(4)} ms /{' '}
                {DEFENSE_ACCURACY[scatterAttack][scatterModel][d.id].toFixed(2)}%
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
