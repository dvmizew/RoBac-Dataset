import {
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileCheck2,
  FileText,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { BacItem } from "../types";
import { MathText } from "./MathText";

interface ItemCardProps {
  item: BacItem;
  score?: number;
  highlighted?: boolean;
  highlightQuery?: string;
  forceRubricOpen?: boolean;
  domId?: string;
}

function itemToMarkdown(item: BacItem): string {
  const lines = [
    `### ${item.materie} — ${item.an} (${item.sesiune}) · ${item.sectiune} #${item.numar_cerinta} (${item.puncte}p)`,
    `- **ID:** \`${item.id}\``,
    `- **Profile:** ${item.profil}`,
    `- **Topic:** ${item.topic_curricular}`,
    "",
  ];
  if (item.context_suport) {
    lines.push("#### Supporting Context", item.context_suport, "");
  }
  lines.push("#### Prompt", item.cerinta_text, "");
  if (item.barem_text) {
    lines.push("#### Official Rubric", item.barem_text);
  } else {
    lines.push("#### Official Rubric", "_No official rubric available._");
  }
  return lines.join("\n");
}

export function ItemCard({
  item,
  score,
  highlighted = false,
  highlightQuery,
  forceRubricOpen,
  domId,
}: ItemCardProps) {
  const [rubricOpen, setRubricOpen] = useState(Boolean(forceRubricOpen));
  const [contextOpen, setContextOpen] = useState(false);
  const [jsonOpen, setJsonOpen] = useState(false);
  const [copiedId, setCopiedId] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);

  useEffect(() => {
    if (forceRubricOpen !== undefined) {
      setRubricOpen(forceRubricOpen);
    }
  }, [forceRubricOpen]);

  useEffect(() => {
    if (highlighted && item.barem_text) {
      setRubricOpen(true);
    }
  }, [highlighted, item.barem_text]);

  const copyText = async (
    value: string,
    setFlag: (next: boolean) => void
  ) => {
    try {
      await navigator.clipboard.writeText(value);
      setFlag(true);
      window.setTimeout(() => setFlag(false), 1500);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <article
      id={domId}
      className={`rounded-xl border bg-white p-5 shadow-xs transition-all dark:bg-slate-900 ${
        highlighted
          ? "border-indigo-500 ring-2 ring-indigo-200 dark:border-indigo-400 dark:ring-indigo-900"
          : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700 dark:bg-indigo-950/70 dark:text-indigo-300">
            {item.materie}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {item.an} · {item.sesiune}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-600 dark:bg-slate-800 dark:text-slate-400">
            {item.profil}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-600 dark:bg-slate-800 dark:text-slate-400">
            {item.sectiune} · #{item.numar_cerinta}
          </span>
          <span className="rounded-md bg-amber-50 px-2 py-0.5 font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
            {item.puncte}p
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-xs">
          {score !== undefined && (
            <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300">
              Score {(score * 100).toFixed(1)}%
            </span>
          )}
          <code className="rounded bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
            {item.id}
          </code>
          <button
            type="button"
            onClick={() => void copyText(item.id, setCopiedId)}
            title="Copy item ID"
            className="rounded p-1 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
          >
            {copiedId ? (
              <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>

      <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">
        <MathText text={item.topic_curricular} highlightQuery={highlightQuery} />
      </div>

      {item.context_suport && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => setContextOpen((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
          >
            {contextOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <FileText className="h-3.5 w-3.5" />
            Supporting context
          </button>
          {contextOpen && (
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-200">
              <MathText text={item.context_suport} highlightQuery={highlightQuery} />
            </div>
          )}
        </div>
      )}

      <div className="mt-3 text-sm text-slate-800 dark:text-slate-100">
        <MathText text={item.cerinta_text} highlightQuery={highlightQuery} />
      </div>

      <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            {item.barem_text ? (
              <button
                type="button"
                onClick={() => setRubricOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 transition-colors hover:bg-emerald-100 dark:bg-emerald-950/60 dark:text-emerald-300 dark:hover:bg-emerald-950"
              >
                {rubricOpen ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
                <FileCheck2 className="h-3.5 w-3.5" />
                {rubricOpen ? "Hide official rubric" : "Show official rubric"}
              </button>
            ) : (
              <span className="text-xs italic text-slate-400 dark:text-slate-500">
                No official rubric available for this item.
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void copyText(itemToMarkdown(item), setCopiedMd)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 dark:hover:text-white"
            >
              {copiedMd ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  Copied MD
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy Markdown
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => setJsonOpen((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs font-medium transition-colors ${
                jsonOpen
                  ? "border-indigo-300 bg-indigo-50 text-indigo-700 dark:border-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                  : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 dark:hover:text-white"
              }`}
            >
              <Code2 className="h-3.5 w-3.5" />
              Raw JSON
            </button>
          </div>
        </div>

        {rubricOpen && item.barem_text && (
          <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50/40 p-3.5 text-sm text-slate-800 dark:border-emerald-900/70 dark:bg-emerald-950/30 dark:text-slate-100">
            <MathText text={item.barem_text} highlightQuery={highlightQuery} />
          </div>
        )}

        {jsonOpen && (
          <pre className="mt-3 max-h-96 overflow-auto rounded-lg border border-slate-200 bg-slate-950 p-3.5 text-xs leading-relaxed text-slate-100 dark:border-slate-700">
            {JSON.stringify(item, null, 2)}
          </pre>
        )}
      </div>
    </article>
  );
}
