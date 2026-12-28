/**
 * Pi extension that registers genai-host's completion gateway as the provider `gateway`, for models of providers the
 * thread has no credentials for. Without `PI_GATEWAY_URL` and `PI_GATEWAY_TOKEN` it does nothing; a model list that
 * cannot be loaded is logged, and the thread starts without these models.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { CompletionModel } from "completion-bridge";

const MODEL_LIST_TIMEOUT_MS = 10_000;
const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

function register(pi: ExtensionAPI, baseUrl: string, models: CompletionModel[]): void {
  pi.registerProvider("gateway", {
    name: "genai-host gateway",
    baseUrl,
    apiKey: "$PI_GATEWAY_TOKEN",
    api: "openai-completions",
    models: models.map((model) => ({
      id: model.id,
      name: model.name,
      reasoning: model.reasoning,
      input: model.input,
      cost: ZERO_COST,
      contextWindow: model.context_window,
      maxTokens: model.max_tokens,
    })),
  });
}

async function fetchModels(baseUrl: string, token: string): Promise<CompletionModel[]> {
  const response = await fetch(`${baseUrl}/models`, {
    headers: { authorization: `Bearer ${token}` },
    signal: AbortSignal.timeout(MODEL_LIST_TIMEOUT_MS),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const payload: unknown = await response.json();
  if (!payload || typeof payload !== "object" || !("data" in payload) || !Array.isArray(payload.data)) {
    throw new Error("the answer is no model list");
  }
  return payload.data as CompletionModel[];
}

/** The message of `error` and of its cause, without `token`: a refused header value is quoted in the error. */
function failureReason(error: unknown, token: string): string {
  const cause = error instanceof Error && error.cause ? ` (${String(error.cause)})` : "";
  return `${String(error)}${cause}`.replaceAll(token, "<token>");
}

export default async function (pi: ExtensionAPI) {
  const baseUrl = process.env.PI_GATEWAY_URL;
  const token = process.env.PI_GATEWAY_TOKEN;
  if (!baseUrl || !token) return;
  let models: CompletionModel[];
  try {
    models = await fetchModels(baseUrl, token);
  } catch (error) {
    console.error(`loading the gateway's models from ${baseUrl} failed: ${failureReason(error, token)}`);
    return;
  }
  // All of them at load, so a resumed session on a gateway model restores it.
  register(pi, baseUrl, models);
  pi.on("session_start", (_event, ctx) => {
    const own = new Set(ctx.modelRegistry.getAvailable().map((model) => model.provider).filter((provider) => provider !== "gateway"));
    // Providers this Pi runs itself are dropped, so each model has one route.
    register(pi, baseUrl, models.filter((model) => !own.has(model.owned_by)));
  });
}
