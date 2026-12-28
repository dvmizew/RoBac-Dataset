import {
  BarChart3,
  BookMarked,
  Moon,
  RefreshCw,
  Search,
  Sparkles,
  Sun,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { fetchHealth, fetchStats } from "./api";
import {
  ExplorerView,
  type InitialExplorerFilter,
} from "./components/ExplorerView";
import { SearchAskView } from "./components/SearchAskView";
import { StatsView } from "./components/StatsView";
import type { HealthResponse, StatsResponse } from "./types";
import { getInitialTab, replaceUrlParams, type TabId } from "./urlState";

export default function App() {
  const [tab, setTab] = useState<TabId>(() => getInitialTab());
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [explorerPreset, setExplorerPreset] =
    useState<InitialExplorerFilter | null>(null);
  const [isDark, setIsDark] = useState<boolean>(() =>
    typeof document !== "undefined"
      ? document.documentElement.classList.contains("dark")
      : false
  );

  const loadInitial = useCallback(() => {
    Promise.all([fetchHealth(), fetchStats()])
      .then(([h, s]) => {
        setHealth(h);
        setStats(s);
        setApiError(null);
      })
      .catch((err: Error) => {
        setApiError(err.message);
      });
  }, []);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  useEffect(() => {
    if (!apiError) return;
    const timer = window.setInterval(loadInitial, 2000);
    return () => window.clearInterval(timer);
  }, [apiError, loadInitial]);

  const toggleTheme = () => {
    const next = !isDark;
    setIsDark(next);
    document.documentElement.classList.toggle("dark", next);
    localStorage.setItem("theme", next ? "dark" : "light");
  };

  const handleTabChange = (nextTab: TabId) => {
    if (nextTab === tab) return;
    replaceUrlParams({ tab: nextTab });
    setTab(nextTab);
  };

  const openExplorerWithFilter = (filter: InitialExplorerFilter) => {
    replaceUrlParams({
      tab: "explorer",
      subject: filter.subject,
      year: filter.year,
    });
    setExplorerPreset({ ...filter, key: Date.now() });
    setTab("explorer");
  };

  return (
    <div className="min-h-screen bg-slate-50 transition-colors dark:bg-slate-950">
      <header className="border-b border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-slate-100">
              RoBac-Dataset
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Romanian National Baccalaureate Exams &amp; Official Rubrics · Explorer &amp; RAG
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {health ? (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  {health.item_count.toLocaleString("en-US")} items
                </span>
                <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  Index: {health.index_backend}
                </span>
              </>
            ) : (
              <span className="rounded-full bg-amber-50 px-2.5 py-1 font-medium text-amber-700 dark:bg-amber-950/60 dark:text-amber-300">
                {apiError ? "API offline" : "Connecting..."}
              </span>
            )}

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
              title={isDark ? "Switch to light mode" : "Switch to dark mode"}
              className="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-slate-50 p-1.5 text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 dark:hover:text-white"
            >
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        <nav className="mx-auto flex max-w-6xl gap-1 px-4">
          {(
            [
              { id: "explorer", label: "Explorer", icon: BookMarked },
              { id: "search", label: "Semantic Search", icon: Search },
              { id: "ask", label: "RAG Ask", icon: Sparkles },
              { id: "stats", label: "Stats", icon: BarChart3 },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => handleTabChange(id)}
                className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
                  active
                    ? "border-indigo-600 text-indigo-700 dark:border-indigo-400 dark:text-indigo-300"
                    : "border-transparent text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                }`}
              >
                <Icon className="h-4 w-4" />
                {label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        {apiError ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
            <div>
              Could not reach the FastAPI backend ({apiError}). Retrying
              automatically... Make sure{" "}
              <code className="rounded bg-amber-100 px-1.5 py-0.5 dark:bg-amber-900/60">
                ./start.sh
              </code>{" "}
              or{" "}
              <code className="rounded bg-amber-100 px-1.5 py-0.5 dark:bg-amber-900/60">
                uvicorn src.api.main:app --reload
              </code>{" "}
              is running.
            </div>
            <button
              type="button"
              onClick={loadInitial}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900 hover:bg-amber-200 dark:border-amber-800 dark:bg-amber-900/60 dark:text-amber-100 dark:hover:bg-amber-900"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry now
            </button>
          </div>
        ) : (
          <>
            {tab === "explorer" && (
              <ExplorerView stats={stats} initialFilter={explorerPreset} />
            )}
            {tab === "search" && (
              <SearchAskView key="search" mode="search" stats={stats} />
            )}
            {tab === "ask" && (
              <SearchAskView key="ask" mode="ask" stats={stats} />
            )}
            {tab === "stats" && (
              <StatsView stats={stats} onSelectFilter={openExplorerWithFilter} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
