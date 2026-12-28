import type { StatsResponse } from "../types";

interface StatsViewProps {
  stats: StatsResponse | null;
}

export function StatsView({ stats }: StatsViewProps) {
  if (!stats) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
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
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Total items</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {stats.total.toLocaleString("en-US")}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Rubric coverage</p>
          <p className="mt-1 text-2xl font-bold text-emerald-700">
            {stats.with_rubric_pct}%
          </p>
          <p className="text-xs text-slate-500">
            {stats.with_rubric_count.toLocaleString("en-US")} /{" "}
            {stats.total.toLocaleString("en-US")} items
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Subjects</p>
          <p className="mt-1 text-2xl font-bold text-indigo-700">
            {disciplines.length}
          </p>
          <p className="text-xs text-slate-500">
            Avg {stats.points_mean} pts / item
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Average length</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {stats.avg_prompt_words} words
          </p>
          <p className="text-xs text-slate-500">
            Rubric: {stats.avg_rubric_words} words
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="mb-4 text-sm font-semibold text-slate-800">
            Distribution by subject
          </h2>
          <div className="space-y-2.5">
            {disciplines.map(([name, count]) => (
              <div key={name} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700">{name}</span>
                  <span className="text-slate-500">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-indigo-500"
                    style={{ width: `${(count / maxDisc) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="mb-4 text-sm font-semibold text-slate-800">
            Distribution by year
          </h2>
          <div className="space-y-2.5">
            {years.map(([yr, count]) => (
              <div key={yr} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700">{yr}</span>
                  <span className="text-slate-500">
                    {count.toLocaleString("en-US")}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-emerald-500"
                    style={{ width: `${(count / maxYear) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
