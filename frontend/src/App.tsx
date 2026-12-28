import { BarChart3, BookMarked, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { fetchHealth, fetchStats } from "./api";
import { ExplorerView } from "./components/ExplorerView";
import { SearchAskView } from "./components/SearchAskView";
import { StatsView } from "./components/StatsView";
import type { HealthResponse, StatsResponse } from "./types";

type Tab = "explorer" | "rag" | "stats";

export default function App() {
  const [tab, setTab] = useState<Tab>("explorer");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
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

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900">
              RoBac-Dataset
            </h1>
            <p className="text-xs text-slate-500">
              Romanian National Baccalaureate Exams &amp; Official Rubrics · Explorer &amp; RAG
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {health ? (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  {health.item_count.toLocaleString("en-US")} items
                </span>
                <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-600">
                  Index: {health.index_backend}
                </span>
              </>
            ) : (
              <span className="rounded-full bg-amber-50 px-2.5 py-1 font-medium text-amber-700">
                {apiError ? "API offline" : "Connecting..."}
              </span>
            )}
          </div>
        </div>

        <nav className="mx-auto flex max-w-6xl gap-1 px-4">
          {(
            [
              { id: "explorer", label: "Explorer", icon: BookMarked },
              { id: "rag", label: "Semantic Search & RAG Ask", icon: Search },
              { id: "stats", label: "Stats", icon: BarChart3 },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
                  active
                    ? "border-indigo-600 text-indigo-700"
                    : "border-transparent text-slate-600 hover:text-slate-900"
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
          <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
            Could not reach the FastAPI backend ({apiError}). Make sure{" "}
            <code className="rounded bg-amber-100 px-1.5 py-0.5">
              uvicorn src.api.main:app --reload
            </code>{" "}
            is running.
          </div>
        ) : (
          <>
            {tab === "explorer" && <ExplorerView stats={stats} />}
            {tab === "rag" && <SearchAskView stats={stats} />}
            {tab === "stats" && <StatsView stats={stats} />}
          </>
        )}
      </main>
    </div>
  );
}
