import katex from "katex";
import { Fragment, type ReactNode, useMemo } from "react";

interface Segment {
  kind: "text" | "inline" | "display";
  content: string;
}

/**
 * Splits text into plain text and KaTeX math segments.
 * Supports explicit LaTeX delimiters ($$...$$, $...$, \[...\], \(...\))
 * and inline PDF-extracted superscript/subscript formulas like `5^{3x}`, `H_2O`, `x^2`.
 */
function parseMathSegments(input: string): Segment[] {
  const segments: Segment[] = [];
  const pattern =
    /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$([^$\n]+?)\$|((?:\([A-Za-z0-9]+\)|[A-Za-z0-9]+)(?:(?:\^\{[^}]+\}|_\{[^}]+\}|\^[A-Za-z0-9+-]+|_[A-Za-z0-9]+))+)/g;

  let lastIndex = 0;
  for (const match of input.matchAll(pattern)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      segments.push({ kind: "text", content: input.slice(lastIndex, start) });
    }

    if (match[1] !== undefined || match[2] !== undefined) {
      segments.push({ kind: "display", content: match[1] ?? match[2] });
    } else if (match[3] !== undefined || match[4] !== undefined) {
      segments.push({ kind: "inline", content: match[3] ?? match[4] });
    } else if (match[5] !== undefined) {
      const token = match[5];
      // Leave snake_case code identifiers & slugs (e.g. nr_cif, bac_2024_...) as plain text
      if (/^[a-z]{2,}_[a-z0-9_]{2,}$/i.test(token)) {
        segments.push({ kind: "text", content: token });
      } else {
        segments.push({ kind: "inline", content: token });
      }
    }
    lastIndex = start + match[0].length;
  }

  if (lastIndex < input.length) {
    segments.push({ kind: "text", content: input.slice(lastIndex) });
  }
  return segments;
}

function normalizeForMatch(text: string): string {
  return text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function extractQueryTerms(query?: string): string[] {
  if (!query) return [];
  const seen = new Set<string>();
  for (const raw of query.trim().split(/[\s,.;:!?()[\]{}"'„”«»]+/)) {
    const norm = normalizeForMatch(raw);
    if (norm.length >= 2) seen.add(norm);
  }
  return [...seen].sort((a, b) => b.length - a.length);
}

function stripDiacriticsWithMap(text: string): {
  clean: string;
  origStarts: number[];
} {
  let clean = "";
  const origStarts: number[] = [];
  let origIdx = 0;
  for (const cp of text) {
    const stripped = normalizeForMatch(cp);
    for (const ch of stripped) {
      clean += ch;
      origStarts.push(origIdx);
    }
    origIdx += cp.length;
  }
  return { clean, origStarts };
}

function highlightTextSegment(text: string, terms: string[]): ReactNode {
  if (terms.length === 0 || !text) return text;

  const { clean, origStarts } = stripDiacriticsWithMap(text);
  const ranges: Array<[number, number]> = [];

  for (const term of terms) {
    let from = 0;
    while (from < clean.length) {
      const idx = clean.indexOf(term, from);
      if (idx === -1) break;
      const endClean = idx + term.length;
      const origStart = origStarts[idx];
      const origEnd =
        endClean < origStarts.length ? origStarts[endClean] : text.length;
      ranges.push([origStart, origEnd]);
      from = idx + term.length;
    }
  }

  if (ranges.length === 0) return text;

  ranges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const merged: Array<[number, number]> = [ranges[0]];
  for (let i = 1; i < ranges.length; i++) {
    const prev = merged[merged.length - 1];
    const curr = ranges[i];
    if (curr[0] <= prev[1]) {
      prev[1] = Math.max(prev[1], curr[1]);
    } else {
      merged.push([curr[0], curr[1]]);
    }
  }

  const nodes: ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < merged.length; i++) {
    const [start, end] = merged[i];
    if (start > cursor) {
      nodes.push(<Fragment key={`t-${i}`}>{text.slice(cursor, start)}</Fragment>);
    }
    nodes.push(
      <mark
        key={`m-${i}`}
        className="rounded-xs bg-amber-200/90 px-0.5 text-slate-900 dark:bg-amber-400/30 dark:text-amber-100"
      >
        {text.slice(start, end)}
      </mark>
    );
    cursor = end;
  }
  if (cursor < text.length) {
    nodes.push(<Fragment key="t-end">{text.slice(cursor)}</Fragment>);
  }
  return nodes;
}

function renderKatex(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    strict: false,
  });
}

interface MathTextProps {
  text: string;
  highlightQuery?: string;
  className?: string;
}

export function MathText({
  text,
  highlightQuery,
  className = "",
}: MathTextProps) {
  const segments = useMemo(() => parseMathSegments(text), [text]);
  const terms = useMemo(
    () => extractQueryTerms(highlightQuery),
    [highlightQuery]
  );

  return (
    <div className={`whitespace-pre-wrap break-words leading-relaxed ${className}`}>
      {segments.map((seg, idx) => {
        if (seg.kind === "text") {
          return (
            <span key={idx}>{highlightTextSegment(seg.content, terms)}</span>
          );
        }
        const html = renderKatex(seg.content, seg.kind === "display");
        if (seg.kind === "display") {
          return (
            <div
              key={idx}
              className="my-2 overflow-x-auto"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        }
        return (
          <span
            key={idx}
            className="inline-block align-baseline"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      })}
    </div>
  );
}
