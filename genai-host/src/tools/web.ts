// The `web_search` and `web_fetch` tools of gigachad's MCP tool server (contract gigachad-tool-server), ported from
// the Pi package pi-web-access (its `web_search` and `fetch_content`) so every harness searches and reads pages like
// terminal Pi does.
// - Search runs the owner's `searchRouting` of `<PI_CODING_AGENT_DIR or ~/.pi/agent>/web-search.json`: its providers
//   in order, moving on for the failure kinds its `fallbackOn` lists. Only the providers that configuration uses are
//   ported: OpenAI (Responses API web_search, API key only), Exa (search API, key only), Brave
// - Keys come from that file (`openaiApiKey`, `exaApiKey`, `braveApiKey`) or the environment (`OPENAI_API_KEY`,
//   `EXA_API_KEY`, `BRAVE_API_KEY`), both read on every call; a key never reaches a result, a log or an error text
// - Fetch reads at most `MAX_RESPONSE_BYTES` of a page: one declaring more is refused unread, one without a
//   content-length is cancelled once past the limit, so its error names the size read, not the page's full size
// - Fetch turns HTML into Markdown (Readability, then Turndown); output longer than `maxInlineContentChars`
//   (default 30000) is cut like pi-web-access cuts it, and `offset` reads the next slice by fetching again
// - Not ported: Pi-login auth for OpenAI, Exa's keyless MCP endpoint, PDF and image extraction, fetch fallbacks,
//   SSRF protection for agents, who have the host anyway: they fetch any http or https URL, loopback included
// - A chat's fetch reaches public addresses only (`publicFetch.ts`): chats are open to logins without host access
import { Readability } from "@mozilla/readability";
import { parseHTML } from "linkedom";
import { join } from "node:path";
import TurndownService from "turndown";
import { type Json, piAgentDir } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { readIfPresent } from "../json.ts";
import { CHAT_ROLE } from "./chatTools.ts";
import type { ToolFactory } from "./deps";
import { fetchPublic } from "./publicFetch.ts";

type Provider = "openai" | "exa" | "brave";
type RecencyFilter = "day" | "week" | "month" | "year";
type FailureKind = "credential" | "auth" | "invalid-request" | "quota" | "transient" | "network" | "invalid-response" | "unknown";
type RoutingKind = FailureKind | "empty";

type Routing = { providers: Provider[]; fallbackOn: RoutingKind[] };
type WebConfig = {
  routing: Routing;
  maxInlineContentChars: number;
  openaiApiKey?: string;
  openaiSearchModel?: string;
  exaApiKey?: string;
  braveApiKey?: string;
};

type SearchResult = { title: string; url: string; snippet: string };
type SearchResponse = { answer: string; results: SearchResult[] };
type SearchOptions = { numResults: number; recencyFilter?: RecencyFilter; domainFilter: string[]; signal: AbortSignal };
type QueryOutcome = { query: string; provider: Provider | null; response?: SearchResponse; error?: string };

const PORTED_PROVIDERS: readonly Provider[] = ["openai", "exa", "brave"];
const ROUTING_KINDS: readonly RoutingKind[] = [
  "credential", "auth", "invalid-request", "quota", "transient", "network", "invalid-response", "unknown", "empty",
];
const RECENCY_FILTERS: readonly RecencyFilter[] = ["day", "week", "month", "year"];
const RECENCY_DAYS: Record<RecencyFilter, number> = { day: 1, week: 7, month: 30, year: 365 };
const RECENCY_LABELS: Record<RecencyFilter, string> = {
  day: "past 24 hours", week: "past week", month: "past month", year: "past year",
};

const DEFAULT_INLINE_CONTENT_CHARS = 30_000;
const MAX_INLINE_CONTENT_CHARS = 200_000;
const DEFAULT_RESULT_COUNT = 5;
const MAX_RESULT_COUNT = 20;
const SEARCH_QUERY_CONCURRENCY = 3;
const MAX_ERROR_BODY_CHARS = 300;
const MILLISECONDS_PER_DAY = 86_400_000;

const OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses";
const OPENAI_DEFAULT_MODEL = "gpt-6-luna";
const OPENAI_TIMEOUT_MS = 60_000;
const EXA_SEARCH_URL = "https://api.exa.ai/search";
const EXA_TIMEOUT_MS = 60_000;
const BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search";
const BRAVE_TIMEOUT_MS = 30_000;

const FETCH_TIMEOUT_MS = 30_000;
const MAX_RESPONSE_BYTES = 5 * 1024 * 1024;
/** A cut moves back to a line break when that keeps at least this share of the slice. */
const LINE_BREAK_MIN_SHARE = 0.8;
const FETCH_USER_AGENT = "OpenAI File Downloader, XaiImageApiFetch/1.0";
const MARKDOWN_FIRST_ACCEPT =
  "text/markdown,text/html;q=0.9,application/xhtml+xml;q=0.9,application/xml;q=0.8,image/avif;q=0.9,image/webp;q=0.9,image/apng;q=0.9,*/*;q=0.7";
const BINARY_CONTENT_TYPES = ["application/octet-stream", "image/", "audio/", "video/", "application/zip", "application/pdf"];

// --- Configuration ---

function configPath(): string {
  return join(piAgentDir(), "web-search.json");
}

type RawConfig = { [key: string]: unknown };

/** The configuration file as JSON; a missing file is an empty one, like pi-web-access reads it. */
async function readConfigFile(): Promise<RawConfig> {
  const path = configPath();
  const text = await readIfPresent(path);
  if (text === undefined) return {};
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new Error(`Failed to parse ${path}: ${errorMessage(error)}`);
  }
}

function inlineContentLimit(raw: RawConfig): number {
  const maxChars = raw.maxInlineContentChars;
  const hasMaxChars = typeof maxChars === "number" && Number.isInteger(maxChars) && maxChars > 0;
  return hasMaxChars ? Math.min(maxChars, MAX_INLINE_CONTENT_CHARS) : DEFAULT_INLINE_CONTENT_CHARS;
}

async function loadConfig(): Promise<WebConfig> {
  const raw = await readConfigFile();
  return {
    routing: parseRouting(raw.searchRouting, configPath()),
    maxInlineContentChars: inlineContentLimit(raw),
    openaiApiKey: nonEmptyString(raw.openaiApiKey),
    openaiSearchModel: nonEmptyString(raw.openaiSearchModel),
    exaApiKey: nonEmptyString(raw.exaApiKey),
    braveApiKey: nonEmptyString(raw.braveApiKey),
  };
}

function parseRouting(value: unknown, path: string): Routing {
  const routing = value as { providers?: unknown; fallbackOn?: unknown } | undefined;
  const providers = routing?.providers;
  const fallbackOn = routing?.fallbackOn;
  if (!Array.isArray(providers) || providers.length === 0 || !Array.isArray(fallbackOn)) {
    throw new Error(`searchRouting in ${path} must name providers and fallbackOn`);
  }
  const unported = providers.filter((provider) => !PORTED_PROVIDERS.includes(provider));
  if (unported.length > 0) {
    throw new Error(`searchRouting in ${path} names providers web_search does not support: ${unported.join(", ")}`);
  }
  return { providers, fallbackOn: fallbackOn.filter((kind) => ROUTING_KINDS.includes(kind)) };
}

/** The key the file sets, else the environment's; pi-web-access's `!command` and `$VAR` sources are refused. */
function apiKey(configured: string | undefined, environmentName: string): string | undefined {
  if (configured?.startsWith("!") || configured?.startsWith("$")) {
    throw new Error(`${environmentName}: command and variable key sources in ${configPath()} are not supported`);
  }
  return configured ?? nonEmptyString(process.env[environmentName]);
}

function providerKey(provider: Provider, config: WebConfig): string | undefined {
  if (provider === "openai") return apiKey(config.openaiApiKey, "OPENAI_API_KEY");
  if (provider === "exa") return apiKey(config.exaApiKey, "EXA_API_KEY");
  return apiKey(config.braveApiKey, "BRAVE_API_KEY");
}

// --- Routing ---

async function routedSearch(query: string, options: SearchOptions, config: WebConfig): Promise<{ provider: Provider; response: SearchResponse }> {
  const { providers, fallbackOn } = config.routing;
  const diagnostics: string[] = [];
  let firstEmpty: { provider: Provider; response: SearchResponse } | undefined;
  for (const provider of providers) {
    const key = providerKey(provider, config);
    if (key === undefined) {
      diagnostics.push(`${provider}: unavailable`);
      continue;
    }
    try {
      const response = await searchWith(provider, key, query, options, config);
      const isEmpty = response.results.length === 0 && !response.answer.trim();
      if (!isEmpty || !fallbackOn.includes("empty")) return { provider, response };
      diagnostics.push(`${provider} [empty]`);
      firstEmpty ??= { provider, response };
    } catch (error) {
      if (options.signal.aborted) throw error;
      const message = redact(errorMessage(error), key);
      const kind = classifyFailure(error, message);
      if (!fallbackOn.includes(kind)) throw new Error(`${provider} search failed (${kind}): ${message}`);
      diagnostics.push(`${provider} [${kind}]: ${message}`);
    }
  }
  if (firstEmpty) return firstEmpty;
  throw new Error(`Configured search routing exhausted:\n  - ${diagnostics.join("\n  - ")}`);
}

function searchWith(provider: Provider, key: string, query: string, options: SearchOptions, config: WebConfig): Promise<SearchResponse> {
  if (provider === "openai") return searchWithOpenAI(query, options, key, config.openaiSearchModel ?? OPENAI_DEFAULT_MODEL);
  if (provider === "exa") return searchWithExa(query, options, key);
  return searchWithBrave(query, options, key);
}

/** pi-web-access's failure kinds, from the HTTP status a provider error names, else its wording. */
function classifyFailure(error: unknown, message: string): FailureKind {
  const text = message.toLowerCase().replace(/_/g, " ");
  const statusMatch = /\b(?:error|status|http)\s+(\d{3})\b/i.exec(message);
  const status = statusMatch ? Number(statusMatch[1]) : undefined;
  if (text.includes("aborted due to timeout")) return "network";
  if (status === 401 || status === 403) return "auth";
  if (status === 400 || status === 422) return "invalid-request";
  if (status === 402 || status === 429) return "quota";
  if (status !== undefined && (status === 408 || status === 425 || status >= 500)) return "transient";
  if (/rate limit|quota|too many requests|usage limit/.test(text)) return "quota";
  if (/unauthorized|forbidden|permission denied|invalid api key|authentication error/.test(text)) return "auth";
  if (/bad request|invalid request/.test(text)) return "invalid-request";
  if (/invalid json|no parseable|invalid response|no web search call|no answer or sources/.test(text)) return "invalid-response";
  if (/temporar|service unavailable|server error|overloaded/.test(text)) return "transient";
  if (error instanceof TypeError || /fetch failed|network|econnreset|econnrefused|enotfound|etimedout|timed out|socket/.test(text)) {
    return "network";
  }
  return "unknown";
}

// --- Providers ---

async function providerFetch(provider: string, url: string, init: RequestInit, key: string, timeoutMs: number, signal: AbortSignal): Promise<Response> {
  const response = await fetch(url, { ...init, signal: AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) });
  if (response.ok) return response;
  const body = redact(await response.text(), key).slice(0, MAX_ERROR_BODY_CHARS);
  throw new Error(`${provider} API error ${response.status}: ${body}`);
}

async function searchWithOpenAI(query: string, options: SearchOptions, key: string, model: string): Promise<SearchResponse> {
  const { allowed, blocked } = splitDomainFilter(options.domainFilter);
  const filters = { ...(allowed.length ? { allowed_domains: allowed } : {}), ...(blocked.length ? { blocked_domains: blocked } : {}) };
  const webSearchTool = { type: "web_search", ...(allowed.length || blocked.length ? { filters } : {}) };
  const body = {
    model,
    instructions: openAIInstructions(options, allowed, blocked),
    input: [{ role: "user", content: [{ type: "input_text", text: query }] }],
    tools: [webSearchTool],
    include: ["web_search_call.action.sources"],
    store: false,
    stream: true,
    tool_choice: "required",
    parallel_tool_calls: true,
  };
  const headers = { Authorization: `Bearer ${key}`, "Content-Type": "application/json", "OpenAI-Beta": "responses=experimental" };
  const init = { method: "POST", headers, body: JSON.stringify(body) };
  const response = await providerFetch("OpenAI", OPENAI_RESPONSES_URL, init, key, OPENAI_TIMEOUT_MS, options.signal);
  const output = parseOpenAIOutput(await response.text());
  if (!output.some(isWebSearchCall)) throw new Error("OpenAI web_search returned no web_search_call");
  const answer = openAIAnswer(output);
  const results = openAIResults(output).slice(0, options.numResults);
  if (!answer && results.length === 0) throw new Error("OpenAI web_search returned no answer or sources");
  return { answer, results };
}

function openAIInstructions(options: SearchOptions, allowed: string[], blocked: string[]): string {
  const lines = [
    "Search the web and return a concise answer grounded only in the web results.",
    "Include clickable source citations in the response text when possible.",
  ];
  if (options.recencyFilter) lines.push(`Prefer sources from the ${RECENCY_LABELS[options.recencyFilter]}.`);
  lines.push(`Prefer around ${options.numResults} distinct sources.`);
  if (allowed.length) lines.push(`Only use sources from: ${allowed.join(", ")}.`);
  if (blocked.length) lines.push(`Do not use sources from: ${blocked.join(", ")}.`);
  return lines.join(" ");
}

type OpenAIItem = { type?: string; [key: string]: unknown };

/** The output items of a Responses API answer, streamed or not; a stream's error event is thrown. */
function parseOpenAIOutput(text: string): OpenAIItem[] {
  const trimmed = text.trim();
  if (trimmed.startsWith("{")) {
    try {
      const payload = JSON.parse(trimmed) as { output?: OpenAIItem[] };
      return Array.isArray(payload.output) ? payload.output : [];
    } catch (error) {
      throw new Error(`OpenAI API returned invalid JSON: ${errorMessage(error)}`);
    }
  }
  const streamedItems: OpenAIItem[] = [];
  let completedOutput: OpenAIItem[] | undefined;
  for (const line of text.split("\n")) {
    const data = line.startsWith("data: ") ? line.slice("data: ".length).trim() : "";
    if (!data || data === "[DONE]") continue;
    let event: { type?: string; item?: OpenAIItem; response?: { output?: OpenAIItem[]; error?: unknown }; error?: unknown };
    try {
      event = JSON.parse(data);
    } catch {
      continue;
    }
    const failure = event.type === "error" ? event.error : event.response?.error;
    if (failure) throw new Error(`OpenAI API stream error: ${openAIErrorText(failure)}`);
    if (event.type === "response.failed") throw new Error("OpenAI API stream failed with no error payload (invalid response)");
    if (event.type === "response.output_item.done" && event.item) streamedItems.push(event.item);
    if (event.type === "response.completed" && Array.isArray(event.response?.output)) completedOutput = event.response.output;
  }
  const output = completedOutput?.length ? completedOutput : streamedItems;
  if (output.length === 0) throw new Error("OpenAI API returned no parseable response output");
  return output;
}

function openAIErrorText(failure: unknown): string {
  if (typeof failure === "string") return failure;
  const { type, code, message } = failure as { type?: unknown; code?: unknown; message?: unknown };
  const detail = [type, code].filter((part) => typeof part === "string").join("/");
  return `${detail ? `(${detail}) ` : ""}${typeof message === "string" ? message : "stream failed"}`;
}

function isWebSearchCall(item: OpenAIItem): boolean {
  return item.type === "web_search_call";
}

type OpenAIMessagePart = { text?: unknown; annotations?: unknown };
type OpenAICitation = { type?: unknown; url?: unknown; title?: unknown; start_index?: unknown; end_index?: unknown };

function openAIMessageParts(output: OpenAIItem[]): OpenAIMessagePart[] {
  return output.filter((item) => item.type === "message").flatMap((item) => (Array.isArray(item.content) ? item.content : []));
}

function openAIAnswer(output: OpenAIItem[]): string {
  const texts = openAIMessageParts(output).flatMap((part) => (typeof part.text === "string" && part.text.trim() ? [part.text] : []));
  return texts.join("\n").trim();
}

/** Cited URLs first (with the text around the citation), then the sources the search call listed. */
function openAIResults(output: OpenAIItem[]): SearchResult[] {
  const results = new Map<string, SearchResult>();
  const add = (url: unknown, title: unknown, snippet = "") => {
    if (typeof url !== "string" || !url.trim()) return;
    const cleanUrl = url.replace(/[?&]utm_source=openai$/, "");
    if (results.has(cleanUrl)) return;
    const hasTitle = typeof title === "string" && title.trim().length > 0;
    results.set(cleanUrl, { title: hasTitle ? title : cleanUrl, url: cleanUrl, snippet });
  };
  for (const part of openAIMessageParts(output)) {
    const text = typeof part.text === "string" ? part.text : "";
    const citations = (Array.isArray(part.annotations) ? part.annotations : []) as OpenAICitation[];
    for (const citation of citations.filter((annotation) => annotation.type === "url_citation")) {
      add(citation.url, citation.title, snippetAround(text, citation.start_index, citation.end_index));
    }
  }
  for (const call of output.filter(isWebSearchCall)) {
    const action = call.action as { sources?: unknown } | undefined;
    for (const group of [action?.sources, call.sources, call.results]) {
      for (const source of (Array.isArray(group) ? group : []) as { url?: unknown; title?: unknown }[]) add(source.url, source.title);
    }
  }
  return [...results.values()];
}

function snippetAround(text: string, start: unknown, end: unknown): string {
  if (typeof start !== "number" || typeof end !== "number" || !text) return "";
  const contextChars = 100;
  const maxSnippetChars = 300;
  const around = text.slice(Math.max(0, start - contextChars), Math.min(text.length, end + contextChars));
  const snippet = around.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").trim();
  return snippet.length > maxSnippetChars ? `${snippet.slice(0, maxSnippetChars - 3)}...` : snippet;
}

type ExaResult = { title?: string; url?: string; publishedDate?: string; author?: string; text?: string; highlights?: unknown };

async function searchWithExa(query: string, options: SearchOptions, key: string): Promise<SearchResponse> {
  const { allowed, blocked } = splitDomainFilter(options.domainFilter);
  const startPublishedDate = options.recencyFilter
    ? new Date(Date.now() - RECENCY_DAYS[options.recencyFilter] * MILLISECONDS_PER_DAY).toISOString()
    : undefined;
  const body = {
    query,
    type: "auto",
    numResults: options.numResults,
    ...(allowed.length ? { includeDomains: allowed } : {}),
    ...(blocked.length ? { excludeDomains: blocked } : {}),
    ...(startPublishedDate ? { startPublishedDate } : {}),
    contents: { highlights: true },
  };
  const headers = { "x-api-key": key, "Content-Type": "application/json", "x-exa-integration": "pi-web-access" };
  const init = { method: "POST", headers, body: JSON.stringify(body) };
  const response = await providerFetch("Exa", EXA_SEARCH_URL, init, key, EXA_TIMEOUT_MS, options.signal);
  const items = ((await response.json()) as { results?: ExaResult[] }).results ?? [];
  const withUrl = items.filter((item): item is ExaResult & { url: string } => typeof item.url === "string" && item.url.length > 0);
  const results = withUrl.map((item) => ({ title: item.title || hostOf(item.url), url: item.url, snippet: "" }));
  const answer = withUrl.flatMap((item) => {
    const highlights = Array.isArray(item.highlights) ? item.highlights.filter((line) => typeof line === "string" && line.trim()) : [];
    const content = highlights.length > 0 ? highlights.join(" ") : (item.text ?? "").trim().slice(0, 1000);
    if (!content) return [];
    return [`${content}\nSource: ${item.title || hostOf(item.url)} (${item.url})${exaMetadata(item)}`];
  });
  return { answer: answer.join("\n\n"), results };
}

function exaMetadata(item: ExaResult): string {
  const parts: string[] = [];
  const date = nonEmptyString(item.publishedDate);
  if (date) parts.push(`Published: ${date.slice(0, 10)}`);
  const author = nonEmptyString(item.author);
  if (author && author !== "N/A") parts.push(`Authors: ${author}`);
  return parts.length > 0 ? `\n${parts.join(" | ")}` : "";
}

async function searchWithBrave(query: string, options: SearchOptions, key: string): Promise<SearchResponse> {
  const { allowed, blocked } = splitDomainFilter(options.domainFilter);
  const siteClause = allowed.map((domain) => `site:${domain}`).join(" OR ");
  const searchQuery = [query, siteClause, ...blocked.map((domain) => `NOT site:${domain}`)].filter(Boolean).join(" ");
  // A domain filter is re-checked on the results, so more are asked for.
  const count = options.domainFilter.length > 0 ? MAX_RESULT_COUNT : options.numResults;
  const params = new URLSearchParams({ q: searchQuery, count: String(count) });
  if (options.recencyFilter) params.set("freshness", `p${options.recencyFilter[0]}`);
  const headers = { "X-Subscription-Token": key, Accept: "application/json" };
  const response = await providerFetch("Brave Search", `${BRAVE_SEARCH_URL}?${params}`, { headers }, key, BRAVE_TIMEOUT_MS, options.signal);
  const data = (await response.json()) as { web?: { results?: { title?: string; url?: string; description?: string }[] } };
  const results: SearchResult[] = [];
  for (const item of data.web?.results ?? []) {
    if (!item.url || !matchesDomainFilter(item.url, allowed, blocked)) continue;
    results.push({ title: stripTags(item.title ?? "") || item.url, url: item.url, snippet: stripTags(item.description ?? "") });
    if (results.length >= options.numResults) break;
  }
  const answer = results.map((result) => `${result.snippet ? `${result.snippet}\n` : ""}Source: ${result.title} (${result.url})`);
  return { answer: answer.join("\n\n"), results };
}

/** Brave marks matched terms with tags and escapes the rest. */
function stripTags(value: string): string {
  return (parseHTML(`<html><body>${value}</body></html>`).document.body.textContent ?? "").trim();
}

function splitDomainFilter(domainFilter: string[]): { allowed: string[]; blocked: string[] } {
  const allowed: string[] = [];
  const blocked: string[] = [];
  for (const raw of domainFilter) {
    const isBlocked = raw.trim().startsWith("-");
    const domain = raw.trim().replace(/^-/, "").replace(/^[a-z]+:\/\//i, "").split("/")[0].toLowerCase();
    const target = isBlocked ? blocked : allowed;
    if (domain && !target.includes(domain)) target.push(domain);
  }
  return { allowed, blocked };
}

function matchesDomainFilter(url: string, allowed: string[], blocked: string[]): boolean {
  const host = URL.parse(url)?.hostname.toLowerCase();
  if (host === undefined) return false;
  const isOn = (domain: string) => host === domain || host.endsWith(`.${domain}`);
  return (allowed.length === 0 || allowed.some(isOn)) && !blocked.some(isOn);
}

// --- web_search ---

type SearchInput = { queries: string[]; numResults: number; recencyFilter?: RecencyFilter; domainFilter: string[] };

function readSearchInput(input: { [key: string]: Json }): SearchInput {
  const rawQueries = Array.isArray(input.queries) ? input.queries : input.query === undefined ? [] : [input.query];
  const queries = rawQueries.filter((query): query is string => typeof query === "string").map((query) => query.trim()).filter(Boolean);
  if (queries.length === 0) throw new Error("No query provided. Use 'query' or 'queries' parameter.");
  const requestedCount = typeof input.numResults === "number" ? Math.floor(input.numResults) : DEFAULT_RESULT_COUNT;
  const recency = RECENCY_FILTERS.find((filter) => filter === input.recencyFilter);
  const domainFilter = Array.isArray(input.domainFilter) ? input.domainFilter.filter((domain) => typeof domain === "string") : [];
  return {
    queries: [...new Set(queries)],
    numResults: Math.max(1, Math.min(requestedCount, MAX_RESULT_COUNT)),
    recencyFilter: recency,
    domainFilter,
  };
}

async function webSearch(input: { [key: string]: Json }, signal: AbortSignal): Promise<ToolResult> {
  const { queries, ...searchOptions } = readSearchInput(input);
  const config = await loadConfig();
  const outcomes = await mapWithConcurrency(queries, SEARCH_QUERY_CONCURRENCY, async (query): Promise<QueryOutcome> => {
    try {
      const { provider, response } = await routedSearch(query, { ...searchOptions, signal }, config);
      return { query, provider, response };
    } catch (error) {
      if (signal.aborted) throw error;
      return { query, provider: null, error: errorMessage(error) };
    }
  });
  const text = boundToLimit(formatSearchOutcomes(outcomes), config.maxInlineContentChars, "\n\n---\n[Output truncated.]");
  const sources = outcomes.flatMap(({ response }) => response?.results ?? []).map(({ title, url }) => ({ title, url }));
  const uniqueSources = [...new Map(sources.map((source) => [source.url, source])).values()];
  return { text, structured: { sources: uniqueSources }, isError: outcomes.every((outcome) => outcome.error !== undefined) };
}

function formatSearchOutcomes(outcomes: QueryOutcome[]): string {
  const providerNames = outcomes.map((outcome) => outcome.provider ?? "unknown");
  let output = outcomes.length === 1
    ? `**Provider:** ${providerNames[0]}\n\n`
    : `**Providers used:** ${providerNames.map((name, index) => `Query ${index + 1}: ${name}`).join("; ")}\n\n`;
  for (const outcome of outcomes) {
    if (outcomes.length > 1) output += `## Query: "${outcome.query}"\n\n`;
    output += outcome.response ? `${formatSearchSummary(outcome.response)}\n\n` : `Error: ${outcome.error}\n\n`;
  }
  return output.trim();
}

function formatSearchSummary({ answer, results }: SearchResponse): string {
  if (results.length === 0) return answer ? `${answer}\n\n---\n\n**Sources:**\nNo sources returned.` : "No results found.";
  const sources = results.map((result, index) => `${index + 1}. ${result.title}\n   ${result.url}`).join("\n\n");
  return answer ? `${answer}\n\n---\n\n**Sources:**\n${sources}` : sources;
}

/** Cuts `text` so that, with `marker` appended, it stays within `maxChars`. */
function boundToLimit(text: string, maxChars: number, marker: string): string {
  return text.length <= maxChars ? text : `${text.slice(0, maxChars - marker.length)}${marker}`;
}

async function mapWithConcurrency<T, R>(items: T[], limit: number, run: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const index = next++;
      results[index] = await run(items[index]);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return results;
}

// --- web_fetch ---

type Page = { title: string; content: string };

async function webFetch(input: { [key: string]: Json }, signal: AbortSignal, isChat: boolean): Promise<ToolResult> {
  const url = typeof input.url === "string" ? input.url.trim() : "";
  if (!url) return { text: "Error: No URL provided. Use the 'url' parameter.", isError: true };
  const offset = typeof input.offset === "number" && input.offset > 0 ? Math.floor(input.offset) : 0;
  const maxChars = inlineContentLimit(await readConfigFile());
  let page: Page;
  try {
    page = await readPage(url, signal, isChat);
  } catch (error) {
    return { text: `Error: ${errorMessage(error)}`, isError: true };
  }
  return { text: pageSlice(page.content, offset, maxChars) };
}

/** pi-web-access's first-slice cut (back to a line break when that keeps most of it), from `offset` on. */
function pageSlice(content: string, offset: number, maxChars: number): string {
  if (offset >= content.length) return `Offset ${offset} is past the end of the page (${content.length} chars).`;
  let endOffset = Math.min(content.length, offset + maxChars);
  if (endOffset < content.length) {
    const lineBreak = content.lastIndexOf("\n", endOffset);
    if (lineBreak >= offset + Math.floor(maxChars * LINE_BREAK_MIN_SHARE)) endOffset = lineBreak + 1;
  }
  const slice = content.slice(offset, endOffset);
  if (endOffset >= content.length) return slice;
  return `${slice}\n\n---\nShowing chars ${offset}-${endOffset} of ${content.length}. Call web_fetch with offset: ${endOffset} for the next slice.`;
}

async function readPage(url: string, signal: AbortSignal, isPublicOnly: boolean): Promise<Page> {
  const parsed = URL.parse(url);
  if (parsed === null || !["http:", "https:"].includes(parsed.protocol)) throw new Error(`Not an http(s) URL: ${url}`);
  const headers = { "User-Agent": FETCH_USER_AGENT, Accept: MARKDOWN_FIRST_ACCEPT, "Accept-Language": "en-US,en;q=0.9" };
  const limited = AbortSignal.any([signal, AbortSignal.timeout(FETCH_TIMEOUT_MS)]);
  const response = await (isPublicOnly ? fetchPublic(parsed, headers, limited) : fetch(parsed, { headers, signal: limited }));
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${response.statusText}`);
  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  const binaryType = BINARY_CONTENT_TYPES.find((type) => contentType.includes(type));
  if (binaryType) throw new Error(`Unsupported content type: ${contentType.split(";")[0]}`);
  const text = await readLimitedText(response);
  const isHtml = contentType.includes("text/html") || contentType.includes("application/xhtml+xml");
  if (!isHtml) return { title: textTitle(text, parsed), content: text };
  return htmlToMarkdown(text);
}

/** The body as text, holding no more than `MAX_RESPONSE_BYTES` of it. */
async function readLimitedText(response: Response): Promise<string> {
  const declaredBytes = Number(response.headers.get("content-length"));
  if (declaredBytes > MAX_RESPONSE_BYTES) {
    await response.body?.cancel();
    throw tooLargeError(declaredBytes);
  }
  const chunks: Uint8Array[] = [];
  let receivedBytes = 0;
  // Throwing out of the loop cancels the stream
  for await (const chunk of response.body ?? []) {
    receivedBytes += chunk.byteLength;
    if (receivedBytes > MAX_RESPONSE_BYTES) throw tooLargeError(receivedBytes);
    chunks.push(chunk);
  }
  return new TextDecoder().decode(Buffer.concat(chunks));
}

function tooLargeError(bytes: number): Error {
  return new Error(`Response too large (${Math.round(bytes / 1024 / 1024)}MB)`);
}

function htmlToMarkdown(html: string): Page {
  const { document } = parseHTML(html);
  const documentTitle = document.title?.trim() ?? "";
  const article = new Readability(document as unknown as Document).parse();
  if (!article?.content) throw new Error("Could not extract readable content from HTML structure");
  const turndown = new TurndownService({ headingStyle: "atx", codeBlockStyle: "fenced" });
  return { title: article.title || documentTitle, content: turndown.turndown(article.content) };
}

function textTitle(text: string, url: URL): string {
  const heading = /^#{1,2}\s+(.+)/m.exec(text)?.[1]?.replace(/\*+/g, "").trim();
  return heading || url.pathname.split("/").pop() || url.href;
}

// --- Helpers ---

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function hostOf(url: string): string {
  return URL.parse(url)?.hostname || url;
}

function redact(text: string, key: string): string {
  return text.split(key).join("[redacted]");
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** A tool's input error or failure as a tool error, never a thrown call. */
function asToolResult(run: (input: { [key: string]: Json }, signal: AbortSignal, isChat: boolean) => Promise<ToolResult>): Tool["call"] {
  return async (input, context) => {
    const isChat = context.role === CHAT_ROLE;
    try {
      const { structured, ...result } = await run(input, context.signal, isChat);
      // Some harnesses give their model the structured content instead of the text, which would lose a thread the answer
      return isChat ? { ...result, structured } : result;
    } catch (error) {
      if (context.signal.aborted) throw error;
      return { text: `Error: ${errorMessage(error)}`, isError: true };
    }
  };
}

export const webTools: ToolFactory = (): Tool[] => [
  {
    name: "web_search",
    description: "Search the web for sources or answers. Prefer 2-4 varied queries.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string" },
        queries: { type: "array", items: { type: "string" }, description: "Run concurrently (up to three at a time); vary the angle" },
        numResults: { type: "integer", minimum: 1, maximum: MAX_RESULT_COUNT, description: `Default ${DEFAULT_RESULT_COUNT}` },
        recencyFilter: { type: "string", enum: [...RECENCY_FILTERS] },
        domainFilter: { type: "array", items: { type: "string" }, description: "Prefix - to exclude" },
      },
    },
    call: asToolResult(webSearch),
  },
  {
    name: "web_fetch",
    description: "Fetch a URL and return its readable content as Markdown; long pages come in slices.",
    inputSchema: {
      type: "object",
      properties: {
        url: { type: "string" },
        offset: { type: "integer", minimum: 0, description: "Character offset to continue a long page from; default 0" },
      },
      required: ["url"],
    },
    call: asToolResult(webFetch),
  },
];
