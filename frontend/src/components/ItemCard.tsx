import {
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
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
  lines.push(
    "#### Official Rubric",
    item.barem_text ?? "_No official rubric available._"
  );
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

  const copyText = async (value: string, setFlag: (next: boolean) => void) => {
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
      className={`rounded-lg border bg-white p-5 transition-colors dark:bg-zinc-900 ${
        highlighted
          ? "border-zinc-900 ring-1 ring-zinc-900 dark:border-zinc-200 dark:ring-zinc-200"
          : "border-zinc-200 dark:border-zinc-800"
      }`}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-zinc-100 pb-2.5 dark:border-zinc-800">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-xs">
          <span className="font-semibold text-zinc-900 dark:text-zinc-100">
            {item.materie}
          </span>
          <span className="text-zinc-500 dark:text-zinc-400">
            {item.an} · {item.sesiune} · {item.profil} · {item.sectiune} #
            {item.numar_cerinta} · {item.puncte}p
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {score !== undefined && (
            <span className="font-mono text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
              {(score * 100).toFixed(0)}% match
            </span>
          )}
          <button
            type="button"
            onClick={() => void copyText(item.id, setCopiedId)}
            title="Copy item ID"
            className="inline-flex items-center gap-1 font-mono text-[11px] text-zinc-400 hover:text-zinc-700 dark:text-zinc-500 dark:hover:text-zinc-300"
          >
            <span>{item.id}</span>
            {copiedId ? (
              <Check className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
            ) : (
              <Copy className="h-3 w-3" />
            )}
          </button>
        </div>
      </div>

      <div className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
        <MathText text={item.topic_curricular} highlightQuery={highlightQuery} />
      </div>

      {item.context_suport && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => setContextOpen((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-medium text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-200"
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
            <div className="mt-2 border-l-2 border-zinc-300 pl-3.5 text-sm text-zinc-700 dark:border-zinc-700 dark:text-zinc-300">
              <MathText text={item.context_suport} highlightQuery={highlightQuery} />
            </div>
          )}
        </div>
      )}

      <div className="mt-3 text-sm text-zinc-800 dark:text-zinc-200">
        <MathText text={item.cerinta_text} highlightQuery={highlightQuery} />
      </div>

      <div className="mt-4 border-t border-zinc-100 pt-3 dark:border-zinc-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            {item.barem_text ? (
              <button
                type="button"
                onClick={() => setRubricOpen((v) => !v)}
                className="inline-flex items-center gap-1 text-xs font-medium text-zinc-700 hover:text-zinc-950 dark:text-zinc-300 dark:hover:text-white"
              >
                {rubricOpen ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
                {rubricOpen ? "Hide rubric" : "Show rubric"}
              </button>
            ) : (
              <span className="text-xs text-zinc-400 dark:text-zinc-500">
                No rubric available
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => void copyText(itemToMarkdown(item), setCopiedMd)}
              className="inline-flex items-center gap-1 text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
            >
              {copiedMd ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Markdown
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => setJsonOpen((v) => !v)}
              className={`inline-flex items-center gap-1 ${
                jsonOpen
                  ? "font-medium text-zinc-950 dark:text-white"
                  : "text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              <Code2 className="h-3.5 w-3.5" />
              JSON
            </button>
          </div>
        </div>

        {rubricOpen && item.barem_text && (
          <div className="mt-3 border-l-2 border-emerald-600/70 pl-4 text-sm text-zinc-800 dark:border-emerald-500/60 dark:text-zinc-200">
            <MathText text={item.barem_text} highlightQuery={highlightQuery} />
          </div>
        )}

        {jsonOpen && (
          <pre className="mt-3 max-h-96 overflow-auto rounded-md border border-zinc-200 bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-200 dark:border-zinc-800">
            {JSON.stringify(item, null, 2)}
          </pre>
        )}
      </div>
    </article>
  );
}
