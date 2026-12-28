import { ChevronDown, ChevronRight, ChevronsUpDown } from "lucide-react";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { askQuestionStream, searchItems } from "../api";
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
  "Cum se calculează numărul de nucleotide cu guanină dintr-un fragment de ADN?",
  "Unde începe digestia proteinelor și ce enzimă acționează asupra lor?",
  "Care este formula elasticității cererii în funcție de preț?",
  "Ce expresie C++ verifică dacă un număr natural are o singură cifră?",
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
  const [thinkingOpen, setThinkingOpen] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [thinkingSecs, setThinkingSecs] = useState<number | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);
  const didAutoRun = useRef(false);
  const requestIdRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const thinkingStartRef = useRef<number | null>(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!isThinking || thinkingStartRef.current === null) return;
    const id = window.setInterval(() => {
      if (thinkingStartRef.current !== null) {
        setThinkingSecs((performance.now() - thinkingStartRef.current) / 1000);
      }
    }, 100);
    return () => window.clearInterval(id);
  }, [isThinking]);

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

      const reqId = ++requestIdRef.current;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setLoading(true);
      setError(null);
      setHighlightedId(null);
      setIsThinking(false);
      setThinkingOpen(false);
      setThinkingSecs(null);
      thinkingStartRef.current = null;

      const commonFilters = {
        top_k: k,
        subject: s || undefined,
        year: y ? Number(y) : undefined,
        has_rubric: hr === "true" ? true : hr === "false" ? false : undefined,
      };

      try {
        if (mode === "search") {
          const res = await searchItems({ query: trimmed, ...commonFilters });
          if (reqId !== requestIdRef.current) return;
          setSearchResult(res);
          setAskResult(null);
        } else {
          setSearchResult(null);
          setAskResult({
            question: trimmed,
            mode: "llm",
            provider: "local",
            answer: "",
            thinking: "",
            citations: [],
            sources: [],
          });
          let sawAnswer = false;
          await askQuestionStream(
            { question: trimmed, ...commonFilters },
            {
              onSources: (data) => {
                if (reqId !== requestIdRef.current) return;
                setAskResult((prev) =>
                  prev
                    ? {
                        ...prev,
                        citations: data.citations,
                        sources: data.sources,
                        provider: data.provider,
                        mode: data.mode,
                      }
                    : prev
                );
              },
              onThinking: (delta) => {
                if (reqId !== requestIdRef.current || !delta) return;
                if (thinkingStartRef.current === null) {
                  thinkingStartRef.current = performance.now();
                  setIsThinking(true);
                  setThinkingOpen(true);
                }
                setAskResult((prev) =>
                  prev ? { ...prev, thinking: (prev.thinking ?? "") + delta } : prev
                );
              },
              onAnswer: (delta) => {
                if (reqId !== requestIdRef.current || !delta) return;
                if (!sawAnswer) {
                  sawAnswer = true;
                  if (thinkingStartRef.current !== null) {
                    setThinkingSecs((performance.now() - thinkingStartRef.current) / 1000);
                    setIsThinking(false);
                    setThinkingOpen(false);
                  }
                }
                setAskResult((prev) =>
                  prev ? { ...prev, answer: prev.answer + delta } : prev
                );
              },
              onDone: (data) => {
                if (reqId !== requestIdRef.current) return;
                if (thinkingStartRef.current !== null) {
                  setThinkingSecs((performance.now() - thinkingStartRef.current) / 1000);
                  setIsThinking(false);
                }
                setAskResult((prev) =>
                  prev ? { ...prev, mode: data.mode, provider: data.provider } : prev
                );
              },
            },
            controller.signal
          );
        }
      } catch (err) {
        if (controller.signal.aborted || reqId !== requestIdRef.current) return;
        setError(err instanceof Error ? err.message : "Unknown error");
        setSearchResult(null);
        setAskResult(null);
      } finally {
        if (reqId === requestIdRef.current) {
          setLoading(false);
          setIsThinking(false);
        }
      }
    },
    [mode, subject, year, hasRubric, topK]
  );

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
  const selectClass =
    "rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-800 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:focus:border-zinc-400";

  return (
    <section className="space-y-5">
      <form
        onSubmit={handleSubmit}
        className="space-y-3 rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900"
      >
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={
              mode === "ask"
                ? "Ask a question about Baccalaureate exams... (press /)"
                : "Search exams and rubrics... (press /)"
            }
            className="flex-1 rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-zinc-400"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center justify-center rounded-md bg-zinc-900 px-5 py-2 text-sm font-medium text-white hover:bg-zinc-800 disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
          >
            {loading
              ? mode === "ask"
                ? "Thinking..."
                : "Searching..."
              : mode === "ask"
                ? "Ask"
                : "Search"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs text-zinc-500 dark:text-zinc-400">
          <select
            aria-label="Subject"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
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
            onChange={(e) => setYear(e.target.value)}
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
            aria-label="Rubric"
            value={hasRubric}
            onChange={(e) => setHasRubric(e.target.value)}
            className={selectClass}
          >
            <option value="">Any rubric</option>
            <option value="true">With rubric</option>
            <option value="false">Without rubric</option>
          </select>

          <select
            aria-label="Top K"
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className={selectClass}
          >
            {[3, 5, 8, 10].map((k) => (
              <option key={k} value={k}>
                Top {k}
              </option>
            ))}
          </select>
        </div>

        {!searchResult && !askResult && (
          <div className="flex flex-wrap items-center gap-1.5 pt-1 text-xs">
            <span className="text-zinc-400 dark:text-zinc-500">Examples:</span>
            {examples.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => {
                  setQuery(sample);
                  void runQuery(sample);
                }}
                className="rounded-md border border-zinc-200 px-2 py-0.5 text-zinc-600 hover:border-zinc-400 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:border-zinc-600 dark:hover:text-zinc-100"
              >
                {sample}
              </button>
            ))}
          </div>
        )}
      </form>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
          {error}
        </div>
      )}

      {askResult && (
        <div className="space-y-5">
          <div className="rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="mb-3 flex items-center justify-between gap-2 text-xs text-zinc-500 dark:text-zinc-400">
              <span className="font-semibold text-zinc-900 dark:text-zinc-100">
                Answer
              </span>
              <span className="font-mono text-[11px]">
                {askResult.mode === "llm" ? askResult.provider : "offline fallback"}
              </span>
            </div>

            {askResult.thinking && askResult.thinking.trim().length > 0 && (
              <div className="mb-4 rounded-md border border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-950/60">
                <button
                  type="button"
                  onClick={() => setThinkingOpen((v) => !v)}
                  className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-200"
                >
                  <span className="inline-flex items-center gap-2">
                    {thinkingOpen ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                    {isThinking ? (
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-500 dark:bg-zinc-400" />
                        Thinking
                        {thinkingSecs !== null ? ` · ${thinkingSecs.toFixed(1)}s` : "..."}
                      </span>
                    ) : (
                      <span>
                        Thought
                        {thinkingSecs !== null ? ` for ${thinkingSecs.toFixed(1)}s` : ""}
                      </span>
                    )}
                  </span>
                  <span className="text-[11px] text-zinc-400 dark:text-zinc-500">
                    {thinkingOpen ? "Hide" : "Show"}
                  </span>
                </button>
                {thinkingOpen && (
                  <div className="max-h-60 overflow-y-auto border-t border-zinc-200 px-3 py-2.5 text-xs leading-relaxed whitespace-pre-wrap text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                    {askResult.thinking}
                  </div>
                )}
              </div>
            )}

            <div className="text-sm text-zinc-800 dark:text-zinc-100">
              {askResult.answer ? (
                <MathText text={askResult.answer} />
              ) : loading ? (
                <span className="text-zinc-400 dark:text-zinc-500">
                  {isThinking ? "Reasoning through sources..." : "Generating answer..."}
                </span>
              ) : null}
            </div>

            {askResult.citations.length > 0 && (
              <div className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                <span className="text-xs text-zinc-400 dark:text-zinc-500">
                  Sources:
                </span>
                {askResult.citations.map((cit) => (
                  <button
                    key={cit.item_id}
                    type="button"
                    onClick={() => focusCitation(cit.item_id)}
                    className={`rounded-md border px-2 py-0.5 text-xs transition-colors ${
                      highlightedId === cit.item_id
                        ? "border-zinc-900 bg-zinc-900 text-white dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-950"
                        : "border-zinc-200 text-zinc-600 hover:border-zinc-400 hover:text-zinc-900 dark:border-zinc-700 dark:text-zinc-300 dark:hover:border-zinc-500"
                    }`}
                  >
                    {cit.materie} · {cit.an}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs text-zinc-500 dark:text-zinc-400">
              <span>{askResult.sources.length} source items</span>
              {askResult.sources.length > 0 && (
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
          <div className="flex items-center justify-between text-xs text-zinc-500 dark:text-zinc-400">
            <div className="flex items-center gap-3">
              <span>
                {searchResult.total_hits} results for &ldquo;{searchResult.query}
                &rdquo;
              </span>
              {searchResult.results.length > 0 && (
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
            <span className="font-mono text-[11px]">{searchResult.backend}</span>
          </div>

          {searchResult.results.length === 0 ? (
            <div className="rounded-lg border border-zinc-200 bg-white p-8 text-center text-sm text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900">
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
