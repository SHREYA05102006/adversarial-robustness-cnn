import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
  Moon,
  ShieldCheck,
  Sun,
  Workflow,
  X,
} from 'lucide-react';
import { EXPERIMENT_CONFIG } from './data/experimentData';
import { SimulatorTab } from './components/SimulatorTab';
import { BenchmarksTab } from './components/BenchmarksTab';
import { EfficiencyTab } from './components/EfficiencyTab';
import { MethodologyTab } from './components/MethodologyTab';

type TabId = 'simulator' | 'benchmarks' | 'efficiency' | 'methodology';

const TABS: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: 'simulator', label: 'Defense Simulator', icon: <Activity className="w-4 h-4" /> },
  { id: 'benchmarks', label: 'Benchmarks & Charts', icon: <BarChart3 className="w-4 h-4" /> },
  { id: 'efficiency', label: 'Efficiency & Trade-offs', icon: <Cpu className="w-4 h-4" /> },
  { id: 'methodology', label: 'Methodology & Pipeline', icon: <Workflow className="w-4 h-4" /> },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('simulator');
  const [isDark, setIsDark] = useState<boolean>(true);
  const [bannerDismissed, setBannerDismissed] = useState<boolean>(false);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors duration-200">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200 dark:border-slate-800/80 bg-white/80 dark:bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center text-white shadow-sm">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm sm:text-base font-bold tracking-tight text-slate-900 dark:text-white">
                  {EXPERIMENT_CONFIG.shortTitle}
                </span>
                <span className="hidden md:inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  <FlaskConical className="w-3 h-3 text-cyan-500" />
                  CIFAR-10
                </span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 line-clamp-1">
                {EXPERIMENT_CONFIG.projectTitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {EXPERIMENT_CONFIG.showPreliminaryBanner && !bannerDismissed && (
              <div className="flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse" />
                <span>{EXPERIMENT_CONFIG.preliminaryBannerText}</span>
                <button
                  onClick={() => setBannerDismissed(true)}
                  aria-label="Dismiss status badge"
                  className="hover:opacity-75 transition-opacity"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            <button
              onClick={() => setIsDark(!isDark)}
              aria-label="Toggle color theme"
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 transition-colors"
            >
              {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <nav className="flex space-x-1 overflow-x-auto pb-px" aria-label="Tabs">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 px-4 py-2.5 text-xs sm:text-sm font-medium border-b-2 whitespace-nowrap transition-colors ${
                    active
                      ? 'border-cyan-500 text-cyan-600 dark:text-cyan-400'
                      : 'border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  {tab.icon}
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {activeTab === 'simulator' && <SimulatorTab />}
        {activeTab === 'benchmarks' && <BenchmarksTab />}
        {activeTab === 'efficiency' && <EfficiencyTab />}
        {activeTab === 'methodology' && <MethodologyTab />}
      </main>
    </div>
  );
}

export default App;
