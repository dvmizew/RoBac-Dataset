import type { StatsResponse } from "../types";
import type { InitialExplorerFilter } from "./ExplorerView";

interface StatsViewProps {
  stats: StatsResponse | null;
  onSelectFilter?: (filter: InitialExplorerFilter) => void;
}

export function StatsView({ stats, onSelectFilter }: StatsViewProps) {
  if (!stats) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Loading statistics...
      </div>
    );
  }

  const disciplines = Object.entries(stats.by_discipline).sort(
    (a, b) => b[1] - a[1]
  );
  const maxDisc = disciplines[0]?.[1] || 1;

  const years = Object.entries(stats.by_year).sort(
    (a, b) => Number(b[0]) - Number(a[0])
  );
  const maxYear = Math.max(...years.map(([, count]) => count), 1);

  return (
    <section className="space-y-6">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Total items
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">
            {stats.total.toLocaleString("en-US")}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Rubric coverage
          </p>
          <p className="mt-1 text-2xl font-bold text-emerald-700 dark:text-emerald-400">
            {stats.with_rubric_pct}%
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {stats.with_rubric_count.toLocaleString("en-US")} /{" "}
            {stats.total.toLocaleString("en-US")} items
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Subjects
          </p>
          <p className="mt-1 text-2xl font-bold text-indigo-700 dark:text-indigo-400">
            {disciplines.length}
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Avg {stats.points_mean} pts / item
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Average length
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">
            {stats.avg_prompt_words} words
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Rubric: {stats.avg_rubric_words} words
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-800 dark:text-slate-200">
              Distribution by subject
            </h2>
            {onSelectFilter && (
              <span className="text-[11px] text-slate-400 dark:text-slate-500">
                Click a row to explore
              </span>
            )}
          </div>
          <div className="space-y-2">
            {disciplines.map(([name, count]) => (
              <button
                key={name}
                type="button"
                onClick={() => onSelectFilter?.({ subject: name })}
                className="group block w-full space-y-1 rounded-md px-1.5 py-1 text-left transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/70"
              >
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700 group-hover:text-indigo-700 dark:text-slate-300 dark:group-hover:text-indigo-300">
                    {name}
                  </span>
                  <span className="text-slate-500 dark:text-slate-400">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-indigo-500 transition-all group-hover:bg-indigo-600 dark:bg-indigo-400"
                    style={{ width: `${(count / maxDisc) * 100}%` }}
                  />
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-800 dark:text-slate-200">
              Distribution by year
            </h2>
            {onSelectFilter && (
              <span className="text-[11px] text-slate-400 dark:text-slate-500">
                Click a row to explore
              </span>
            )}
          </div>
          <div className="space-y-2">
            {years.map(([yr, count]) => (
              <button
                key={yr}
                type="button"
                onClick={() => onSelectFilter?.({ year: yr })}
                className="group block w-full space-y-1 rounded-md px-1.5 py-1 text-left transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/70"
              >
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700 group-hover:text-emerald-700 dark:text-slate-300 dark:group-hover:text-emerald-300">
                    {yr}
                  </span>
                  <span className="text-slate-500 dark:text-slate-400">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-emerald-500 transition-all group-hover:bg-emerald-600 dark:bg-emerald-400"
                    style={{ width: `${(count / maxYear) * 100}%` }}
                  />
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
