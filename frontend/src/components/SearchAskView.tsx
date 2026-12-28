import { BookOpen, ChevronsUpDown, Search, Sparkles } from "lucide-react";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { askQuestion, searchItems } from "../api";
import type { AskResponse, SearchResponse, StatsResponse } from "../types";
import { getUrlParams, replaceUrlParams } from "../urlState";
import { ItemCard } from "./ItemCard";
import { MathText } from "./MathText";

interface SearchAskViewProps {
  mode: "search" | "ask";
  stats: StatsResponse | null;
}

const SEARCH_EXAMPLES = [
  "ADN bicatenar guanină",
  "expresie C++",
  "elasticitatea cererii",
  "derivata funcției",
];

const ASK_EXAMPLES = [
  "How do you compute guanine nucleotides in DNA?",
  "Where does protein digestion start and which enzyme acts on it?",
  "What is the formula for demand elasticity?",
  "How do you check if a number has one digit in C++?",
];

function readInitialSearchState(mode: "search" | "ask") {
  const params = getUrlParams();
  if (params.get("tab") !== mode) {
    return { q: "", subject: "", year: "", hasRubric: "", topK: 5 };
  }
  const parsedK = Number(params.get("top_k") ?? "5");
  return {
    q: params.get("q") ?? "",
    subject: params.get("subject") ?? "",
    year: params.get("year") ?? "",
    hasRubric: params.get("has_rubric") ?? "",
    topK: [3, 5, 8, 10].includes(parsedK) ? parsedK : 5,
  };
}

export function SearchAskView({ mode, stats }: SearchAskViewProps) {
  const init = readInitialSearchState(mode);

  const [query, setQuery] = useState(init.q);
  const [subject, setSubject] = useState(init.subject);
  const [year, setYear] = useState(init.year);
  const [hasRubric, setHasRubric] = useState(init.hasRubric);
  const [topK, setTopK] = useState(init.topK);
  const [allRubricsOpen, setAllRubricsOpen] = useState<boolean | undefined>(
    undefined
  );

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);
  const [highlightedId, setHighlightedId] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);
  const didAutoRun = useRef(false);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      inputRef.current?.focus();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const subjects = stats ? Object.keys(stats.by_discipline).sort() : [];
  const years = stats
    ? Object.keys(stats.by_year)
        .map(Number)
        .sort((a, b) => b - a)
    : [];

  const runQuery = useCallback(
    async (
      rawQuery: string,
      opts?: {
        subject?: string;
        year?: string;
        hasRubric?: string;
        topK?: number;
      }
    ) => {
      const trimmed = rawQuery.trim();
      if (!trimmed) return;

      const s = opts?.subject ?? subject;
      const y = opts?.year ?? year;
      const hr = opts?.hasRubric ?? hasRubric;
      const k = opts?.topK ?? topK;

      replaceUrlParams({
        tab: mode,
        q: trimmed,
        subject: s || undefined,
        year: y || undefined,
        has_rubric: hr || undefined,
        top_k: k !== 5 ? k : undefined,
      });

      setLoading(true);
      setError(null);
      setHighlightedId(null);

      const commonFilters = {
        top_k: k,
        subject: s || undefined,
        year: y ? Number(y) : undefined,
        has_rubric: hr === "true" ? true : hr === "false" ? false : undefined,
      };

      try {
        if (mode === "search") {
          const res = await searchItems({ query: trimmed, ...commonFilters });
          setSearchResult(res);
          setAskResult(null);
        } else {
          const res = await askQuestion({ question: trimmed, ...commonFilters });
          setAskResult(res);
          setSearchResult(null);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unknown error");
      } finally {
        setLoading(false);
      }
    },
    [mode, subject, year, hasRubric, topK]
  );

  // Auto-run if user opened a shared link with ?tab=search&q=... or ?tab=ask&q=...
  useEffect(() => {
    if (didAutoRun.current) return;
    didAutoRun.current = true;
    if (init.q.trim()) {
      void runQuery(init.q, {
        subject: init.subject,
        year: init.year,
        hasRubric: init.hasRubric,
        topK: init.topK,
      });
    }
  }, [init.q, init.subject, init.year, init.hasRubric, init.topK, runQuery]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runQuery(query);
  };

  const focusCitation = (itemId: string) => {
    setHighlightedId(itemId);
    const el = document.getElementById(`source-${itemId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const examples = mode === "ask" ? ASK_EXAMPLES : SEARCH_EXAMPLES;

  const filterSelectClass =
    "rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100";

  return (
    <section className="space-y-5">
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-200">
          {mode === "ask" ? (
            <>
              <Sparkles className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
              Ask a question grounded in official Baccalaureate exams &amp; rubrics
            </>
          ) : (
            <>
              <Search className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
              Semantic search across exam prompts &amp; official rubrics
            </>
          )}
        </div>

        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={
              mode === "ask"
                ? "Press / to ask — e.g., How do you compute guanine nucleotides in DNA?"
                : "Press / to search — e.g., C++ expression, demand elasticity, ADN bicatenar..."
            }
            className="flex-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? "Searching..." : mode === "ask" ? "Ask" : "Search"}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-slate-600 dark:text-slate-400">
          <label className="flex items-center gap-1.5">
            Subject:
            <select
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              className={filterSelectClass}
            >
              <option value="">All</option>
              {subjects.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-1.5">
            Year:
            <select
              value={year}
              onChange={(e) => setYear(e.target.value)}
              className={filterSelectClass}
            >
              <option value="">All</option>
              {years.map((y) => (
                <option key={y} value={y}>
                  {y}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-1.5">
            Rubric:
            <select
              value={hasRubric}
              onChange={(e) => setHasRubric(e.target.value)}
              className={filterSelectClass}
            >
              <option value="">Any</option>
              <option value="true">With rubric</option>
              <option value="false">Without rubric</option>
            </select>
          </label>
          <label className="flex items-center gap-1.5">
            Top-K:
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className={filterSelectClass}
            >
              {[3, 5, 8, 10].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>
        </div>

        {!searchResult && !askResult && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-slate-400 dark:text-slate-500">Try:</span>
            {examples.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => {
                  setQuery(sample);
                  void runQuery(sample);
                }}
                className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-slate-600 transition-colors hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-700 dark:hover:bg-indigo-950/60 dark:hover:text-indigo-300"
              >
                {sample}
              </button>
            ))}
          </div>
        )}
      </form>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300">
          Error: {error}
        </div>
      )}

      {askResult && (
        <div className="space-y-5">
          <div className="rounded-xl border border-indigo-200 bg-white p-5 shadow-xs dark:border-indigo-900/70 dark:bg-slate-900">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-indigo-900 dark:text-indigo-300">
                <Sparkles className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                Grounded Answer
              </h2>
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                {askResult.mode === "llm"
                  ? `LLM: ${askResult.provider}`
                  : "Offline fallback (retrieval + rubrics)"}
              </span>
            </div>

            <div className="text-sm text-slate-800 dark:text-slate-100">
              <MathText text={askResult.answer} highlightQuery={askResult.question} />
            </div>

            {askResult.citations.length > 0 && (
              <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
                <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-600 dark:text-slate-400">
                  <BookOpen className="h-3.5 w-3.5" />
                  Citations (click to jump to source item and official rubric):
                </p>
                <div className="flex flex-wrap gap-2">
                  {askResult.citations.map((cit) => (
                    <button
                      key={cit.item_id}
                      type="button"
                      onClick={() => focusCitation(cit.item_id)}
                      className={`rounded-lg border px-2.5 py-1 text-left text-xs transition-colors ${
                        highlightedId === cit.item_id
                          ? "border-indigo-500 bg-indigo-50 text-indigo-900 dark:border-indigo-400 dark:bg-indigo-950/70 dark:text-indigo-200"
                          : "border-slate-200 bg-slate-50 text-slate-700 hover:border-indigo-300 hover:bg-indigo-50/50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-600 dark:hover:bg-indigo-950/40"
                      }`}
                    >
                      <span className="font-semibold">{cit.materie}</span> ·{" "}
                      {cit.an} ({cit.sectiune}) ·{" "}
                      <span className="text-emerald-700 dark:text-emerald-400">
                        {(cit.score * 100).toFixed(0)}%
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                Source exam items &amp; official rubrics ({askResult.sources.length})
              </h3>
              {askResult.sources.length > 0 && (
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
            {askResult.sources.map((src) => (
              <ItemCard
                key={src.item.id}
                domId={`source-${src.item.id}`}
                item={src.item}
                score={src.score}
                highlighted={highlightedId === src.item.id}
                highlightQuery={askResult.question}
                forceRubricOpen={allRubricsOpen}
              />
            ))}
          </div>
        </div>
      )}

      {searchResult && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
            <div className="flex items-center gap-3">
              <span>
                <strong className="text-slate-800 dark:text-slate-200">
                  {searchResult.total_hits}
                </strong>{" "}
                results for &ldquo;{searchResult.query}&rdquo;
              </span>
              {searchResult.results.length > 0 && (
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
            <span>Index: {searchResult.backend}</span>
          </div>
          {searchResult.results.length === 0 ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
              No results found.
            </div>
          ) : (
            searchResult.results.map((res) => (
              <ItemCard
                key={res.item.id}
                item={res.item}
                score={res.score}
                highlightQuery={searchResult.query}
                forceRubricOpen={allRubricsOpen}
              />
            ))
          )}
        </div>
      )}
    </section>
  );
}
