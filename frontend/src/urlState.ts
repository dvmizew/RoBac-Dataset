export type TabId = "explorer" | "search" | "ask" | "stats";

const VALID_TABS = new Set<string>(["explorer", "search", "ask", "stats"]);

export function getUrlParams(): URLSearchParams {
  return new URLSearchParams(window.location.search);
}

export function getInitialTab(): TabId {
  const raw = getUrlParams().get("tab");
  return raw && VALID_TABS.has(raw) ? (raw as TabId) : "explorer";
}

/**
 * Replaces the URL query string with only the provided non-empty entries,
 * keeping shareable URLs tidy without polluting browser history.
 */
export function replaceUrlParams(
  entries: Record<string, string | number | undefined | null>
): void {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(entries)) {
    if (value !== undefined && value !== null && String(value).trim() !== "") {
      params.set(key, String(value));
    }
  }
  const qs = params.toString();
  const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
  window.history.replaceState(null, "", nextUrl);
}
