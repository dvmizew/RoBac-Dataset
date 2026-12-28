import katex from "katex";
import { useMemo } from "react";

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

function renderKatex(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    strict: false,
  });
}

interface MathTextProps {
  text: string;
  className?: string;
}

export function MathText({ text, className = "" }: MathTextProps) {
  const segments = useMemo(() => parseMathSegments(text), [text]);

  return (
    <div className={`whitespace-pre-wrap break-words leading-relaxed ${className}`}>
      {segments.map((seg, idx) => {
        if (seg.kind === "text") {
          return <span key={idx}>{seg.content}</span>;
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
