// The contract every completion adapter fulfils: OpenAI's chat-completions JSON as plain values, the operations and `CompletionError`.
// - Imports nothing: no Pi type may leak in, and HTTP (`Request`, `Response`, SSE bytes, `[DONE]`) stays with the caller.
// - Fields these types do not name still pass through an adapter that forwards; no layer strips or validates them away.

/** Pi's thinking ladder: the same values as pi-ai's `ModelThinkingLevel`. */
export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

/** One row of `GET /v1/models`. */
export type CompletionModel = {
  /** `<provider>/<model id>` */
  id: string;
  object: "model";
  created: 0;
  /** The provider. */
  owned_by: string;
  name: string;
  context_window: number;
  max_tokens: number;
  input: ("text" | "image")[];
  reasoning: boolean;
  /** Empty when the model cannot reason. */
  thinking_levels: ThinkingLevel[];
};

export type ContentPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } | string };

export type ToolCall = { id: string; type: "function"; function: { name: string; arguments: string } };

/** LiteLLM's Anthropic convention: signed thinking carried across turns. */
export type ThinkingBlock =
  | { type: "thinking"; thinking: string; signature?: string }
  | { type: "redacted_thinking"; data?: string };

export type CompletionMessage = {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  content?: string | ContentPart[] | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  thinking_blocks?: ThinkingBlock[];
};

export type CompletionTool = {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown>; strict?: boolean };
};

export type CompletionRequest = {
  model: string;
  messages: CompletionMessage[];
  tools?: CompletionTool[];
  tool_choice?: "auto" | "none" | "required" | object;
  stream?: boolean;
  stream_options?: { include_usage?: boolean };
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  reasoning_effort?: "none" | ThinkingLevel;
};

export type TokenUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: { cached_tokens?: number; cache_creation_tokens?: number };
  completion_tokens_details?: { reasoning_tokens?: number };
  /** What the call cost in dollars, where the adapter counts it. */
  cost_usd?: number;
};

export type FinishReason = "stop" | "length" | "tool_calls";

export type Completion = {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: {
    index: number;
    message: {
      role: "assistant";
      content: string | null;
      tool_calls?: ToolCall[];
      reasoning_content?: string;
      thinking_blocks?: ThinkingBlock[];
    };
    finish_reason: FinishReason;
  }[];
  usage: TokenUsage;
};

/** Deltas of one tool call share an `index`; their `arguments` concatenate to JSON. */
export type ToolCallDelta = { index: number; id?: string; type?: "function"; function?: { name?: string; arguments?: string } };

export type CompletionChunk = {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: {
    index: number;
    delta: {
      role?: "assistant";
      content?: string;
      reasoning_content?: string;
      thinking_blocks?: ThinkingBlock[];
      tool_calls?: ToolCallDelta[];
    };
    finish_reason: FinishReason | null;
  }[];
  usage?: TokenUsage | null;
};

/** A failure after the first chunk; always the last value of a stream. */
export type StreamFailure = { error: { message: string; type: string } };

export type CompletionResult =
  /** `request.stream` falsy */
  | { type: "completion"; completion: Completion }
  /** `request.stream` true. Single use; iterating never throws, a failure is one last `StreamFailure`. */
  | { type: "stream"; chunks: AsyncIterable<CompletionChunk | StreamFailure> };

/** Runs completions. Every adapter is one. */
export interface Completer {
  /**
   * Run one chat completion.
   *
   * - A failure before the first chunk rejects, for streams too; one with a known status is a `CompletionError`
   * - `signal` is the one way to cancel the upstream call: a caller that stops iterating early must abort it
   */
  complete(request: CompletionRequest, signal: AbortSignal): Promise<CompletionResult>;
  /** Ends what this instance itself started. Synchronous, idempotent, never throws. No call may follow. */
  close(): void;
}

export type UsageWindow = "5h" | "7d" | "week" | "month" | "api";
export type UsageLimit = { window: UsageWindow; label?: string; usedPercent: number; resetsAt: string | null };
/** Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit. */
export type UsageReset = { id: string; kind: "5h" | "weekly" | "model" | "full"; count: number; endsAt: string | null };
export type UsageReport = { provider: string; limits?: UsageLimit[]; resets?: UsageReset[]; error?: { message: string; status: number } };
export type UsageBody = { fetchedAt: string; reports: UsageReport[] };
/** `requestId` makes a repeated request redeem once. */
export type ResetRedemption = { grantId: string; requestId: string };
export const RESET_RESULTS = ["reset", "already_used", "not_limited", "cooldown", "ineligible", "unavailable"] as const;
export type ResetResult = (typeof RESET_RESULTS)[number];

/**
 * How a call goes on whose allowance is used up: with the API `key` of `account`, or with `isApiBudget` on the
 * provider's API budget, until `until`. Empty: repeat it as it was, perhaps on another login by now.
 */
export type Relief = { account?: string; key?: string; keySavedAt?: string; isApiBudget?: boolean; until?: string };
/** What a call on an account's API key cost; `keySavedAt` as its `Relief` named the key, `isRefused`: Anthropic refused the key. */
export type KeySpend = { account: string; keySavedAt: string; usd: number; isRefused: boolean };
/** The host's Claude accounts and their API keys. */
export interface ClaudeCredits {
  relieve(): Promise<Relief>;
  /** Whether `relieve` would give a key now: every account is used up and a key has credit left. */
  hasCredit(): Promise<boolean>;
  spent(spend: KeySpend): Promise<void>;
}

/** Completions plus the catalogue and the quota: what genai-host holds. */
export interface CompletionBridge extends Completer {
  /** The models with a usable login. */
  models(): Promise<CompletionModel[]>;
  /**
   * Whether the catalogue knows the id (`<provider>/<model id>` or a bare model id) and may serve it.
   * Independent of whether an Anthropic login exists; rejects only when the catalogue cannot be read.
   */
  serves(model: string): Promise<boolean>;
  /** The providers' quotas, cached 60 s with failures included; `refresh` bypasses the cache. */
  usage(options?: { refresh?: boolean }): Promise<UsageBody>;
  /** Spend one banked reset of the Anthropic login in use now; the next `usage` reads anew. */
  redeemUsageReset(redemption: ResetRedemption): Promise<ResetResult>;
  /**
   * For a caller outside the bridge whose own call to `provider` was refused for its limit; `complete` does it by itself.
   * Undefined when repeating the call now gains nothing.
   */
  relieve(provider: string): Promise<Relief | undefined>;
  /** Whether calls to `provider` go on by paid credit now, although its subscription is used up. */
  hasCredit(provider: string): Promise<boolean>;
  /** Report the cost of a call made with the key of a `Relief`. */
  spent(spend: KeySpend): Promise<void>;
}

/** An upstream or request failure with a known HTTP status; any other error is an internal failure. */
export class CompletionError extends Error {
  /** `body`: the upstream's own JSON error body, whole; absent when it sent none. */
  constructor(
    readonly status: number,
    message: string,
    readonly body?: unknown,
  ) {
    super(message);
  }
}
