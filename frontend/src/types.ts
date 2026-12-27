export interface Doc { document_id: string; filename: string; company?: string | null; year?: number | null; pages?: number }
export interface Example { question: string; instant: boolean; company?: string; row?: string; value?: number }
export interface Corpus { corpus_id: string; version: number; documents: Doc[]; document_count: number; examples?: Example[] }
export interface Job { status: string; stage: string; error?: string | null }
export interface Citation { document_id: string; filename?: string; company?: string; page: number | null; chunk_id: string; quote: string }
export interface CompanyEntry {
  company: string; status: string; value: string | null; currency: string | null; fiscal_period: string | null; reason: string | null;
}
export interface Answer {
  status: "answered" | "partial" | "not_found" | "invalid_evidence";
  schema: string;
  final_answer: string | number | boolean | string[];
  reasoning_summary?: string;
  citations: Citation[];
  verification?: { passed: boolean; issues: string[] };
  comparative?: { winner: string | null; companies: CompanyEntry[] } | null;
  usage?: { total_tokens?: number };
  path?: string;
  interpreted_as?: string;
  calculation?: { operation: string; unit: "percent" | "ratio" | "amount"; operands: { question: string; value: number }[] };
  cached?: boolean;
  corrected?: boolean;
  corpus_version?: number;
}
export interface Stage { stage: string; detail: string }
export interface Turn { id: number; question: string; stages: Stage[]; answer?: Answer; error?: string; seconds?: number }
export interface Metrics {
  total: number; verified_rate: number; cache_rate: number; p50_latency_ms: number; p95_latency_ms: number;
  input_tokens: number; output_tokens: number;
  by_status: Record<string, number>; by_path: Record<string, number>; stage_ms: Record<string, number>;
}
