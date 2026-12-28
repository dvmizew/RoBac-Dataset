import {
  BarChart2,
  BookOpen,
  MessageSquare,
  Moon,
  RefreshCw,
  Search,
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
    setExplorerPreset(null);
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
    <div className="min-h-screen bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <header className="sticky top-0 z-20 border-b border-zinc-200 bg-white/90 backdrop-blur-sm dark:border-zinc-800 dark:bg-zinc-950/90">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-baseline gap-3">
            <span className="text-base font-semibold tracking-tight text-zinc-950 dark:text-white">
              RoBac
            </span>
            {health && (
              <span className="hidden text-xs text-zinc-500 sm:inline dark:text-zinc-400">
                {health.item_count.toLocaleString("en-US")} items · {health.index_backend}
              </span>
            )}
          </div>

          <nav className="flex items-center gap-1">
            {(
              [
                { id: "explorer", label: "Explorer", icon: BookOpen },
                { id: "search", label: "Search", icon: Search },
                { id: "ask", label: "Ask", icon: MessageSquare },
                { id: "stats", label: "Stats", icon: BarChart2 },
              ] as const
            ).map(({ id, label, icon: Icon }) => {
              const active = tab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => handleTabChange(id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-sm font-medium transition-colors ${
                    active
                      ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950"
                      : "text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">{label}</span>
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            title={isDark ? "Light mode" : "Dark mode"}
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-zinc-200 text-zinc-600 transition-colors hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900 dark:hover:text-zinc-100"
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-6">
        {apiError ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300">
            <div>
              Backend unreachable ({apiError}). Retrying automatically — start
              with{" "}
              <code className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-xs dark:bg-zinc-800">
                ./start.sh
              </code>
              .
            </div>
            <button
              type="button"
              onClick={loadInitial}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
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
