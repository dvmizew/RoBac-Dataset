export interface BacItem {
  id: string;
  an: number;
  sesiune: string;
  materie: string;
  profil: string;
  sectiune: string;
  numar_cerinta: string;
  context_suport: string | null;
  cerinta_text: string;
  barem_text: string | null;
  puncte: number;
  topic_curricular: string;
}

export interface HealthResponse {
  status: string;
  item_count: number;
  dataset_path: string;
  index_ready: boolean;
  index_backend: string;
  index_model: string;
  llm_provider: string;
}

export interface ItemsResponse {
  total: number;
  limit: number;
  offset: number;
  items: BacItem[];
}

export interface StatsResponse {
  total: number;
  by_discipline: Record<string, number>;
  by_year: Record<string, number>;
  by_section: Record<string, number>;
  by_session: Record<string, number>;
  by_profile: Record<string, number>;
  points_total: number;
  points_mean: number;
  points_min: number;
  points_max: number;
  avg_prompt_words: number;
  avg_rubric_words: number;
  max_prompt_words: number;
  max_rubric_words: number;
  with_context_count: number;
  with_context_pct: number;
  with_rubric_count: number;
  with_rubric_pct: number;
}

export interface SearchResultItem {
  score: number;
  item: BacItem;
}

export interface SearchResponse {
  query: string;
  backend: string;
  total_hits: number;
  results: SearchResultItem[];
}

export interface Citation {
  item_id: string;
  materie: string;
  an: number;
  sesiune: string;
  sectiune: string;
  numar_cerinta: string;
  score: number;
  has_rubric: boolean;
}

export interface AskResponse {
  question: string;
  mode: "llm" | "retrieval_fallback";
  provider: string;
  answer: string;
  thinking?: string | null;
  citations: Citation[];
  sources: SearchResultItem[];
}

export interface GradeResponse {
  item_id: string;
  mode: "llm" | "deterministic" | "rubric_only";
  provider: string;
  score: number;
  max_score: number;
  verdict: "correct" | "partial" | "incorrect" | "ungraded";
  correct_points: string[];
  missing_points: string[];
  feedback: string;
  official_rubric: string;
}
