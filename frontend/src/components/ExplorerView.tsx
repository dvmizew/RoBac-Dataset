import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  ChevronsUpDown,
  RotateCcw,
  Search,
  Shuffle,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { fetchItems, fetchRandomItem } from "../api";
import type { BacItem, StatsResponse } from "../types";
import { getUrlParams, replaceUrlParams } from "../urlState";
import { ItemCard } from "./ItemCard";

export interface InitialExplorerFilter {
  subject?: string;
  year?: string;
  key?: number;
}

interface ExplorerViewProps {
  stats: StatsResponse | null;
  initialFilter?: InitialExplorerFilter | null;
}

const PAGE_SIZE = 10;

function readInitialExplorerState(initialFilter?: InitialExplorerFilter | null) {
  if (initialFilter) {
    return {
      subject: initialFilter.subject ?? "",
      year: initialFilter.year ?? "",
      session: "",
      hasRubric: "",
      q: "",
      offset: 0,
    };
  }
  const params = getUrlParams();
  const parsedOffset = Number(params.get("offset") ?? "0");
  return {
    subject: params.get("subject") ?? "",
    year: params.get("year") ?? "",
    session: params.get("session") ?? "",
    hasRubric: params.get("has_rubric") ?? "",
    q: params.get("q") ?? "",
    offset: Number.isFinite(parsedOffset) && parsedOffset >= 0 ? parsedOffset : 0,
  };
}

export function ExplorerView({ stats, initialFilter }: ExplorerViewProps) {
  const init = readInitialExplorerState(initialFilter);

  const [subject, setSubject] = useState(init.subject);
  const [year, setYear] = useState(init.year);
  const [session, setSession] = useState(init.session);
  const [hasRubric, setHasRubric] = useState(init.hasRubric);
  const [qInput, setQInput] = useState(init.q);
  const [debouncedQ, setDebouncedQ] = useState(init.q);
  const [offset, setOffset] = useState(init.offset);
  const [allRubricsOpen, setAllRubricsOpen] = useState<boolean | undefined>(
    undefined
  );

  const [items, setItems] = useState<BacItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [randomItem, setRandomItem] = useState<BacItem | null>(null);
  const [randomLoading, setRandomLoading] = useState(false);
  const searchInputRef = useRef<HTMLInputElement>(null);

  // Debounce quick text search input
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQ((prev) => {
        if (prev !== qInput) setOffset(0);
        return qInput;
      });
    }, 250);
    return () => window.clearTimeout(timer);
  }, [qInput]);

  // '/' shortcut focuses the quick filter input
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      searchInputRef.current?.focus();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // Apply filter preset when navigating from StatsView
  useEffect(() => {
    if (!initialFilter) return;
    setSubject(initialFilter.subject ?? "");
    setYear(initialFilter.year ?? "");
    setSession("");
    setHasRubric("");
    setQInput("");
    setDebouncedQ("");
    setOffset(0);
    setRandomItem(null);
  }, [initialFilter]);

  // Sync active filters to URL
  useEffect(() => {
    replaceUrlParams({
      tab: "explorer",
      subject: subject || undefined,
      year: year || undefined,
      session: session || undefined,
      has_rubric: hasRubric || undefined,
      q: debouncedQ.trim() || undefined,
      offset: offset > 0 ? offset : undefined,
    });
  }, [subject, year, session, hasRubric, debouncedQ, offset]);

  const subjects = stats ? Object.keys(stats.by_discipline).sort() : [];
  const years = stats
    ? Object.keys(stats.by_year)
        .map(Number)
        .sort((a, b) => b - a)
    : [];
  const sessions = stats ? Object.keys(stats.by_session).sort() : [];

  const activeFilterPayload = {
    subject: subject || undefined,
    year: year ? Number(year) : undefined,
    session: session || undefined,
    has_rubric:
      hasRubric === "true" ? true : hasRubric === "false" ? false : undefined,
    q: debouncedQ.trim() || undefined,
  };

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetchItems({
      subject: subject || undefined,
      year: year ? Number(year) : undefined,
      session: session || undefined,
      has_rubric:
        hasRubric === "true" ? true : hasRubric === "false" ? false : undefined,
      q: debouncedQ.trim() || undefined,
      limit: PAGE_SIZE,
      offset,
    })
      .then((res) => {
        if (!cancelled) {
          setItems(res.items);
          setTotal(res.total);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [subject, year, session, hasRubric, debouncedQ, offset]);

  const pickRandom = async () => {
    setRandomLoading(true);
    setError(null);
    try {
      const picked = await fetchRandomItem(activeFilterPayload);
      setRandomItem(picked);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load random item");
    } finally {
      setRandomLoading(false);
    }
  };

  const resetFilters = () => {
    setSubject("");
    setYear("");
    setSession("");
    setHasRubric("");
    setQInput("");
    setDebouncedQ("");
    setOffset(0);
    setRandomItem(null);
  };

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  const selectClass =
    "w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100";

  return (
    <section className="space-y-5">
      <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400">
              Subject
            </label>
            <select
              value={subject}
              onChange={(e) => {
                setSubject(e.target.value);
                setOffset(0);
                setRandomItem(null);
              }}
              className={selectClass}
            >
              <option value="">All subjects</option>
              {subjects.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400">
              Year
            </label>
            <select
              value={year}
              onChange={(e) => {
                setYear(e.target.value);
                setOffset(0);
                setRandomItem(null);
              }}
              className={selectClass}
            >
              <option value="">All years</option>
              {years.map((y) => (
                <option key={y} value={y}>
                  {y}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400">
              Session
            </label>
            <select
              value={session}
              onChange={(e) => {
                setSession(e.target.value);
                setOffset(0);
                setRandomItem(null);
              }}
              className={selectClass}
            >
              <option value="">All sessions</option>
              {sessions.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400">
              Official rubric
            </label>
            <select
              value={hasRubric}
              onChange={(e) => {
                setHasRubric(e.target.value);
                setOffset(0);
                setRandomItem(null);
              }}
              className={selectClass}
            >
              <option value="">Any</option>
              <option value="true">With rubric</option>
              <option value="false">Without rubric</option>
            </select>
          </div>

          <div className="flex items-end gap-2">
            <button
              type="button"
              onClick={() => void pickRandom()}
              disabled={randomLoading || total === 0}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 disabled:opacity-40"
            >
              <Shuffle className="h-3.5 w-3.5" />
              Random
            </button>
            <button
              type="button"
              onClick={resetFilters}
              title="Reset all filters"
              className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-slate-50 p-2 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            ref={searchInputRef}
            type="text"
            value={qInput}
            onChange={(e) => {
              setQInput(e.target.value);
              setRandomItem(null);
            }}
            placeholder="Quick text filter (press /) — matches prompts, rubrics, and topics ignoring diacritics..."
            className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500"
          />
          {qInput && (
            <button
              type="button"
              onClick={() => {
                setQInput("");
                setDebouncedQ("");
                setOffset(0);
              }}
              aria-label="Clear text filter"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:text-slate-700 dark:hover:text-slate-200"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {randomItem ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-200 bg-indigo-50/70 px-4 py-3 text-xs dark:border-indigo-900/70 dark:bg-indigo-950/40">
            <span className="font-semibold text-indigo-900 dark:text-indigo-200">
              Practice Mode — Random exam item (rubric hidden by default)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void pickRandom()}
                disabled={randomLoading}
                className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Shuffle className="h-3.5 w-3.5" />
                Next random
              </button>
              <button
                type="button"
                onClick={() => setRandomItem(null)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to list
              </button>
            </div>
          </div>

          <ItemCard
            key={randomItem.id}
            item={randomItem}
            highlightQuery={debouncedQ.trim() || undefined}
          />
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-slate-600 dark:text-slate-400">
            <div className="flex flex-wrap items-center gap-3">
              <span>
                Showing{" "}
                <strong className="text-slate-900 dark:text-slate-100">
                  {items.length}
                </strong>{" "}
                of{" "}
                <strong className="text-slate-900 dark:text-slate-100">
                  {total.toLocaleString("en-US")}
                </strong>{" "}
                items
              </span>
              {items.length > 0 && (
                <button
                  type="button"
                  onClick={() => setAllRubricsOpen((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  <ChevronsUpDown className="h-3.5 w-3.5" />
                  {allRubricsOpen ? "Collapse all rubrics" : "Expand all rubrics"}
                </button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={offset === 0 || loading}
                onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Previous
              </button>
              <span className="text-xs font-medium">
                Page {currentPage} / {totalPages}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total || loading}
                onClick={() => setOffset((o) => o + PAGE_SIZE)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {loading ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
              Loading items...
            </div>
          ) : items.length === 0 ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
              No items match the selected filters.
            </div>
          ) : (
            <div className="space-y-4">
              {items.map((item) => (
                <ItemCard
                  key={item.id}
                  item={item}
                  highlightQuery={debouncedQ.trim() || undefined}
                  forceRubricOpen={allRubricsOpen}
                />
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}
