import {
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileText,
  PenLine,
} from "lucide-react";
import { KeyboardEvent, useEffect, useState } from "react";
import { gradeAnswer } from "../api";
import type { BacItem, GradeResponse } from "../types";
import { MathText } from "./MathText";

interface ItemCardProps {
  item: BacItem;
  score?: number;
  highlighted?: boolean;
  highlightQuery?: string;
  forceRubricOpen?: boolean;
  defaultPracticeOpen?: boolean;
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
  defaultPracticeOpen = false,
  domId,
}: ItemCardProps) {
  const [rubricOpen, setRubricOpen] = useState(Boolean(forceRubricOpen));
  const [contextOpen, setContextOpen] = useState(false);
  const [jsonOpen, setJsonOpen] = useState(false);
  const [practiceOpen, setPracticeOpen] = useState(
    Boolean(defaultPracticeOpen && item.barem_text)
  );
  const [studentAnswer, setStudentAnswer] = useState("");
  const [grading, setGrading] = useState(false);
  const [gradeError, setGradeError] = useState<string | null>(null);
  const [gradeResult, setGradeResult] = useState<GradeResponse | null>(null);
  const [copiedId, setCopiedId] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);

  const submitGrade = async () => {
    const trimmed = studentAnswer.trim();
    if (!trimmed || grading) return;
    setGrading(true);
    setGradeError(null);
    try {
      const res = await gradeAnswer({
        item_id: item.id,
        student_answer: trimmed,
      });
      setGradeResult(res);
      setRubricOpen(true);
    } catch (err) {
      setGradeError(err instanceof Error ? err.message : "Could not grade answer");
    } finally {
      setGrading(false);
    }
  };

  const onAnswerKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      void submitGrade();
    }
  };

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

          <div className="flex items-center gap-3 text-xs">
            {item.barem_text && (
              <button
                type="button"
                onClick={() => setPracticeOpen((v) => !v)}
                className={`inline-flex items-center gap-1 ${
                  practiceOpen
                    ? "font-medium text-zinc-950 dark:text-white"
                    : "text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                }`}
              >
                <PenLine className="h-3.5 w-3.5" />
                Practice
              </button>
            )}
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

        {practiceOpen && item.barem_text && (
          <div className="mt-3 space-y-3 rounded-md border border-zinc-200 bg-zinc-50 p-3.5 dark:border-zinc-800 dark:bg-zinc-950/60">
            <div className="flex items-center justify-between text-xs text-zinc-500 dark:text-zinc-400">
              <span className="font-medium text-zinc-800 dark:text-zinc-200">
                Practice answer ({item.puncte}p max)
              </span>
              {!rubricOpen && (
                <span>Try answering before peeking at the rubric</span>
              )}
            </div>

            <textarea
              rows={3}
              value={studentAnswer}
              onChange={(e) => setStudentAnswer(e.target.value)}
              onKeyDown={onAnswerKeyDown}
              placeholder="Write your solution in Romanian... (Ctrl+Enter to grade)"
              className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-zinc-400"
            />

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void submitGrade()}
                  disabled={grading || !studentAnswer.trim()}
                  className="rounded-md bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                >
                  {grading
                    ? "Grading..."
                    : gradeResult
                      ? "Re-grade"
                      : "Grade answer"}
                </button>
                {(studentAnswer || gradeResult) && (
                  <button
                    type="button"
                    onClick={() => {
                      setStudentAnswer("");
                      setGradeResult(null);
                      setGradeError(null);
                    }}
                    className="rounded-md border border-zinc-300 px-2.5 py-1.5 text-xs text-zinc-600 hover:text-zinc-900 dark:border-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-100"
                  >
                    Clear
                  </button>
                )}
              </div>
              {gradeResult && (
                <span className="text-[11px] text-zinc-400 dark:text-zinc-500">
                  {gradeResult.mode === "llm"
                    ? `AI estimate (${gradeResult.provider}) based on official rubric`
                    : gradeResult.mode === "deterministic"
                      ? "Deterministic check"
                      : "Offline self-grade"}
                </span>
              )}
            </div>

            {gradeError && (
              <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
                {gradeError}
              </div>
            )}

            {gradeResult && (
              <div className="space-y-2.5 rounded-md border border-zinc-200 bg-white p-3.5 dark:border-zinc-800 dark:bg-zinc-900">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-baseline gap-2">
                    <span className="font-mono text-base font-semibold text-zinc-900 dark:text-zinc-100">
                      {gradeResult.verdict === "ungraded"
                        ? "Self-grade"
                        : `${gradeResult.score} / ${gradeResult.max_score}p`}
                    </span>
                    <span
                      className={`text-xs font-medium ${
                        gradeResult.verdict === "correct"
                          ? "text-emerald-700 dark:text-emerald-400"
                          : gradeResult.verdict === "partial"
                            ? "text-amber-700 dark:text-amber-400"
                            : gradeResult.verdict === "incorrect"
                              ? "text-red-700 dark:text-red-400"
                              : "text-zinc-500 dark:text-zinc-400"
                      }`}
                    >
                      {gradeResult.verdict === "correct"
                        ? "Full credit"
                        : gradeResult.verdict === "partial"
                          ? "Partial credit"
                          : gradeResult.verdict === "incorrect"
                            ? "Needs work"
                            : "Compare with rubric"}
                    </span>
                  </div>
                </div>

                {gradeResult.verdict !== "ungraded" && gradeResult.max_score > 0 && (
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-zinc-900 transition-all dark:bg-zinc-200"
                      style={{
                        width: `${Math.min(100, Math.round((gradeResult.score / gradeResult.max_score) * 100))}%`,
                      }}
                    />
                  </div>
                )}

                <p className="text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
                  <MathText text={gradeResult.feedback} />
                </p>

                {gradeResult.correct_points.length > 0 && (
                  <ul className="space-y-1 text-xs text-emerald-800 dark:text-emerald-300">
                    {gradeResult.correct_points.map((pt, i) => (
                      <li key={i} className="flex gap-1.5">
                        <span>✓</span>
                        <span>{pt}</span>
                      </li>
                    ))}
                  </ul>
                )}

                {gradeResult.missing_points.length > 0 && (
                  <ul className="space-y-1 text-xs text-amber-800 dark:text-amber-300">
                    {gradeResult.missing_points.map((pt, i) => (
                      <li key={i} className="flex gap-1.5">
                        <span>•</span>
                        <span>{pt}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        )}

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
