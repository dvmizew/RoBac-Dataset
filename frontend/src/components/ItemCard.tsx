import { ChevronDown, ChevronRight, FileCheck2, FileText } from "lucide-react";
import { useEffect, useState } from "react";
import type { BacItem } from "../types";
import { MathText } from "./MathText";

interface ItemCardProps {
  item: BacItem;
  score?: number;
  highlighted?: boolean;
  domId?: string;
}

export function ItemCard({
  item,
  score,
  highlighted = false,
  domId,
}: ItemCardProps) {
  const [rubricOpen, setRubricOpen] = useState(false);
  const [contextOpen, setContextOpen] = useState(false);

  useEffect(() => {
    if (highlighted && item.barem_text) {
      setRubricOpen(true);
    }
  }, [highlighted, item.barem_text]);

  return (
    <article
      id={domId}
      className={`rounded-xl border bg-white p-5 shadow-xs transition-all ${
        highlighted
          ? "border-indigo-500 ring-2 ring-indigo-200"
          : "border-slate-200 hover:border-slate-300"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700">
            {item.materie}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
            {item.an} · {item.sesiune}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-600">
            {item.profil}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-600">
            {item.sectiune} · #{item.numar_cerinta}
          </span>
          <span className="rounded-md bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
            {item.puncte}p
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {score !== undefined && (
            <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700">
              Score {(score * 100).toFixed(1)}%
            </span>
          )}
          <code className="rounded bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-500">
            {item.id}
          </code>
        </div>
      </div>

      <p className="mt-2 text-xs text-slate-500">{item.topic_curricular}</p>

      {item.context_suport && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => setContextOpen((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900"
          >
            {contextOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            <FileText className="h-3.5 w-3.5" />
            Supporting context
          </button>
          {contextOpen && (
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700">
              <MathText text={item.context_suport} />
            </div>
          )}
        </div>
      )}

      <div className="mt-3 text-sm text-slate-800">
        <MathText text={item.cerinta_text} />
      </div>

      <div className="mt-4 border-t border-slate-100 pt-3">
        {item.barem_text ? (
          <div>
            <button
              type="button"
              onClick={() => setRubricOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 transition-colors hover:bg-emerald-100"
            >
              {rubricOpen ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              <FileCheck2 className="h-3.5 w-3.5" />
              {rubricOpen ? "Hide official rubric" : "Show official rubric"}
            </button>
            {rubricOpen && (
              <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50/40 p-3.5 text-sm text-slate-800">
                <MathText text={item.barem_text} />
              </div>
            )}
          </div>
        ) : (
          <span className="text-xs italic text-slate-400">
            No official rubric available for this item.
          </span>
        )}
      </div>
    </article>
  );
}
