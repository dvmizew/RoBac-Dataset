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

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQ(qInput);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [qInput]);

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
    "w-full rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:focus:border-zinc-400";

  return (
    <section className="space-y-4">
      <div className="space-y-3 rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
        <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-5">
          <select
            aria-label="Subject"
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

          <select
            aria-label="Year"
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

          <select
            aria-label="Session"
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

          <select
            aria-label="Rubric"
            value={hasRubric}
            onChange={(e) => {
              setHasRubric(e.target.value);
              setOffset(0);
              setRandomItem(null);
            }}
            className={selectClass}
          >
            <option value="">Any rubric</option>
            <option value="true">With rubric</option>
            <option value="false">Without rubric</option>
          </select>

          <div className="col-span-2 flex gap-2 lg:col-span-1">
            <button
              type="button"
              onClick={() => void pickRandom()}
              disabled={randomLoading || total === 0}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-md bg-zinc-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-zinc-800 disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
            >
              <Shuffle className="h-3.5 w-3.5" />
              Random
            </button>
            <button
              type="button"
              onClick={resetFilters}
              title="Reset filters"
              className="inline-flex items-center justify-center rounded-md border border-zinc-300 px-2.5 py-1.5 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-400" />
          <input
            ref={searchInputRef}
            type="text"
            value={qInput}
            onChange={(e) => {
              setQInput(e.target.value);
              setOffset(0);
              setRandomItem(null);
            }}
            placeholder="Filter by keyword... (press /)"
            className="w-full rounded-md border border-zinc-300 bg-white py-1.5 pl-9 pr-9 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-zinc-400"
          />
          {qInput && (
            <button
              type="button"
              onClick={() => {
                setQInput("");
                setDebouncedQ("");
                setOffset(0);
              }}
              aria-label="Clear filter"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
          {error}
        </div>
      )}

      {randomItem ? (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-600 dark:text-zinc-400">
            <span className="font-medium text-zinc-900 dark:text-zinc-100">
              Random practice item
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void pickRandom()}
                disabled={randomLoading}
                className="inline-flex items-center gap-1 rounded-md bg-zinc-900 px-2.5 py-1 font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                <Shuffle className="h-3.5 w-3.5" />
                Next
              </button>
              <button
                type="button"
                onClick={() => setRandomItem(null)}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-300 px-2.5 py-1 font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to list
              </button>
            </div>
          </div>

          <ItemCard
            key={randomItem.id}
            item={randomItem}
            defaultPracticeOpen
            highlightQuery={debouncedQ.trim() || undefined}
          />
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-500 dark:text-zinc-400">
            <div className="flex items-center gap-3">
              <span>
                {total.toLocaleString("en-US")} items
              </span>
              {items.length > 0 && (
                <button
                  type="button"
                  onClick={() => setAllRubricsOpen((v) => !v)}
                  className="inline-flex items-center gap-1 hover:text-zinc-900 dark:hover:text-zinc-100"
                >
                  <ChevronsUpDown className="h-3.5 w-3.5" />
                  {allRubricsOpen ? "Collapse rubrics" : "Expand rubrics"}
                </button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={offset === 0 || loading}
                onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-300 px-2 py-1 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>
              <span className="font-mono">
                {currentPage}/{totalPages}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total || loading}
                onClick={() => setOffset((o) => o + PAGE_SIZE)}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-300 px-2 py-1 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {loading ? (
            <div className="py-12 text-center text-sm text-zinc-500">
              Loading...
            </div>
          ) : items.length === 0 ? (
            <div className="rounded-lg border border-zinc-200 bg-white p-8 text-center text-sm text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900">
              No items match the selected filters.
            </div>
          ) : (
            <div className="space-y-3">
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
