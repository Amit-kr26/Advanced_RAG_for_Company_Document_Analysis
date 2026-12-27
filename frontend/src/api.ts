import type { Answer, Corpus, Job, Metrics, Stage } from "./types";

export function apiKey(): string {
  return sessionStorage.getItem("apiKey") ?? "";
}

async function request(url: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (apiKey()) headers.set("X-API-Key", apiKey());
  const response = await fetch(url, { ...init, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error?.message ?? `Request failed (${response.status})`);
  }
  return response;
}

const json = <T>(url: string, init?: RequestInit) => request(url, init).then((r) => r.json() as Promise<T>);

export const listCorpora = () => json<{ corpora: Corpus[]; read_only: boolean }>("/api/v1/corpora");
export const getJob = (id: string) => json<Job>(`/api/v1/jobs/${id}`);
export const getMetrics = () => json<Metrics>("/api/v1/stats");
export const deleteCorpus = (id: string) => json(`/api/v1/corpora/${id}`, { method: "DELETE" });

export function upload(files: File[], corpusId?: string) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  const url = corpusId ? `/api/v1/corpora/${corpusId}/versions` : "/api/v1/corpora";
  return json<{ corpus_id: string; job_id: string }>(url, { method: "POST", body: form });
}

export async function pageImage(corpusId: string, documentId: string, page: number, quote: string, version?: number) {
  const params = new URLSearchParams({ quote: quote.slice(0, 500) });
  if (version) params.set("version", String(version));
  const response = await request(`/api/v1/corpora/${corpusId}/documents/${encodeURIComponent(documentId)}/pages/${page}?${params}`);
  return { url: URL.createObjectURL(await response.blob()), highlighted: response.headers.get("X-Highlighted") === "1" };
}

/** Splits a server-sent-event buffer into complete events and the unfinished remainder. */
export function parseSse(buffer: string): { events: { event: string; data: unknown }[]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.flatMap((block) => {
    const event = /^event: (.*)$/m.exec(block)?.[1];
    const data = /^data: (.*)$/m.exec(block)?.[1];
    return event && data ? [{ event, data: JSON.parse(data) as unknown }] : [];
  });
  return { events, rest };
}

export async function ask(corpusId: string, question: string, schema: string, history: string[], onStage: (stage: Stage) => void): Promise<Answer> {
  const response = await request(`/api/v1/corpora/${corpusId}/questions/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, schema, history }),
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("The connection closed before an answer arrived. Ask again.");
    const parsed = parseSse(buffer + value);
    buffer = parsed.rest;
    for (const { event, data } of parsed.events) {
      if (event === "stage") onStage(data as Stage);
      if (event === "result") return data as Answer;
      if (event === "error") throw new Error((data as { message: string }).message);
    }
  }
}
