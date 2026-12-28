import type { StatsResponse } from "../types";
import type { InitialExplorerFilter } from "./ExplorerView";

interface StatsViewProps {
  stats: StatsResponse | null;
  onSelectFilter?: (filter: InitialExplorerFilter) => void;
}

export function StatsView({ stats, onSelectFilter }: StatsViewProps) {
  if (!stats) {
    return (
      <div className="py-12 text-center text-sm text-zinc-500">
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
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-zinc-500 dark:text-zinc-400">Items</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-zinc-950 dark:text-white">
            {stats.total.toLocaleString("en-US")}
          </p>
        </div>
        <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Rubric coverage
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold text-zinc-950 dark:text-white">
            {stats.with_rubric_pct}%
          </p>
          <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
            {stats.with_rubric_count.toLocaleString("en-US")} /{" "}
            {stats.total.toLocaleString("en-US")}
          </p>
        </div>
        <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-zinc-500 dark:text-zinc-400">Subjects</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-zinc-950 dark:text-white">
            {disciplines.length}
          </p>
          <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
            Avg {stats.points_mean}p / item
          </p>
        </div>
        <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Average length
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold text-zinc-950 dark:text-white">
            {stats.avg_prompt_words}w
          </p>
          <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
            Rubric {stats.avg_rubric_words}w
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              By subject
            </h2>
            {onSelectFilter && (
              <span className="text-[11px] text-zinc-400">Click to filter</span>
            )}
          </div>
          <div className="space-y-1.5">
            {disciplines.map(([name, count]) => (
              <button
                key={name}
                type="button"
                onClick={() => onSelectFilter?.({ subject: name })}
                className="group block w-full space-y-1 rounded px-1.5 py-1 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/60"
              >
                <div className="flex justify-between text-xs">
                  <span className="text-zinc-700 group-hover:text-zinc-950 dark:text-zinc-300 dark:group-hover:text-white">
                    {name}
                  </span>
                  <span className="font-mono text-zinc-500 dark:text-zinc-400">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-zinc-800 dark:bg-zinc-300"
                    style={{ width: `${(count / maxDisc) * 100}%` }}
                  />
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              By year
            </h2>
            {onSelectFilter && (
              <span className="text-[11px] text-zinc-400">Click to filter</span>
            )}
          </div>
          <div className="space-y-1.5">
            {years.map(([yr, count]) => (
              <button
                key={yr}
                type="button"
                onClick={() => onSelectFilter?.({ year: yr })}
                className="group block w-full space-y-1 rounded px-1.5 py-1 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/60"
              >
                <div className="flex justify-between text-xs">
                  <span className="font-mono text-zinc-700 group-hover:text-zinc-950 dark:text-zinc-300 dark:group-hover:text-white">
                    {yr}
                  </span>
                  <span className="font-mono text-zinc-500 dark:text-zinc-400">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-zinc-800 dark:bg-zinc-300"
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
