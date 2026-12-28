/**
 * Pi extension: a call refused for its limit goes on, on another Claude account, an API key's credits or Mistral's API
 * budget, as genai-host at `PI_GATEWAY_URL` says; without a gateway it does nothing.
 * Load it after the extension that marks Mistral calls as Vibe calls, whose mark it removes.
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { KeySpend, Relief } from "../contract";
import { isKeyRefused } from "./relief";

const LIMIT_STATUS = 429;
// Replaces a key's refusal, which Pi would not repeat, with a rate limit, which it does; never say "billing" here
export const KEY_REFUSED_LIMIT = "429 rate limit: Anthropic refused the API key in use, or it has no credit left";
// Longer than genai-host waits for the backend
const TIMEOUT_MS = 35_000;

type KeyStore = {
  setRuntimeApiKey(provider: string, key: string): Promise<void>;
  removeRuntimeApiKey(provider: string): Promise<void>;
};

// Pi gives extensions no public way to set a key over a stored login
function keyStoreOf(ctx: ExtensionContext): KeyStore {
  const { runtime } = ctx.modelRegistry as unknown as { runtime?: Partial<KeyStore> };
  if (typeof runtime?.setRuntimeApiKey !== "function" || typeof runtime.removeRuntimeApiKey !== "function") {
    throw new Error("this Pi takes no API key at run time");
  }
  return runtime as KeyStore;
}

function withoutVibeMark(payload: unknown): unknown {
  const { metadata, ...rest } = payload as { metadata?: Record<string, unknown> };
  if (metadata?.call_source === undefined) return undefined;
  const { call_source: _mark, ...others } = metadata;
  return Object.keys(others).length ? { ...rest, metadata: others } : rest;
}

export default function (pi: ExtensionAPI): void {
  const url = process.env.PI_GATEWAY_URL;
  const token = process.env.PI_GATEWAY_TOKEN;
  if (!url || !token) return;
  const reliefs = new Map<string, Relief>();
  let paying: Relief | undefined;

  async function post(path: string, body: unknown): Promise<Response> {
    const response = await fetch(`${url}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`genai-host answered ${response.status}`);
    return response;
  }

  async function end(provider: string, ctx: ExtensionContext): Promise<void> {
    const relief = reliefs.get(provider);
    reliefs.delete(provider);
    if (relief?.key) await keyStoreOf(ctx).removeRuntimeApiKey(provider);
  }

  // Runs before every call, repeats included, and before Pi reads its login
  pi.on("context", async (_event, ctx) => {
    for (const [provider, { until }] of [...reliefs]) {
      if (until === undefined || Date.parse(until) <= Date.now()) await end(provider, ctx);
    }
    paying = ctx.model?.provider === "anthropic" ? reliefs.get("anthropic") : undefined;
  });

  pi.on("before_provider_request", (event, ctx) =>
    ctx.model?.provider === "mistral" && reliefs.get("mistral")?.isApiBudget ? withoutVibeMark(event.payload) : undefined,
  );

  pi.on("after_provider_response", async ({ status }, ctx) => {
    const provider = ctx.model?.provider;
    // A 429 while already relieved is a short throttle, which Pi's own retry waits out
    if (status !== LIMIT_STATUS || provider === undefined || reliefs.has(provider)) return;
    try {
      const relief = (await (await post("/relief", { provider })).json()) as Relief;
      const store = relief.key ? keyStoreOf(ctx) : undefined;
      if (relief.key || relief.isApiBudget) reliefs.set(provider, relief);
      // Remembered before: Pi may put the key in and still throw
      if (relief.key) await store?.setRuntimeApiKey(provider, relief.key);
    } catch (error) {
      console.error(`api-credits: no way around the limit of ${provider}: ${String(error)}`);
    }
  });

  // Also before a reload, whose new instance knows nothing of the key
  pi.on("session_shutdown", async (_event, ctx) => {
    for (const provider of [...reliefs.keys()]) await end(provider, ctx);
  });

  pi.on("message_end", async ({ message }, ctx) => {
    if (message.role !== "assistant" || !paying?.account || !paying.keySavedAt) return;
    const isRefused = isKeyRefused(message.errorMessage);
    const spend: KeySpend = { account: paying.account, keySavedAt: paying.keySavedAt, usd: message.usage.cost.total, isRefused };
    paying = undefined;
    if (!isRefused && spend.usd === 0) return;
    // Before the repeat, which must not get the same key again
    await post("/spend", spend).catch((error) => console.error(`api-credits: a call's cost was not recorded: ${String(error)}`));
    if (!isRefused) return;
    await end("anthropic", ctx).catch((error) => console.error(`api-credits: the refused key was not taken out: ${String(error)}`));
    return { message: { ...message, errorMessage: KEY_REFUSED_LIMIT } };
  });
}
