/** The one `CompletionBridge` of this genai-host. Importing it starts nothing. */
import type { ClaudeCredits, CompletionBridge } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
import { loadToken } from "../auth.ts";
import { type BackendRequest, createBackendRequest } from "../tools/backend.ts";

/** Longer than the backend waits for its look at the accounts. */
const RELIEF_TIMEOUT_MS = 30_000;

export function backendClaudeCredits(requestBackend: () => Promise<BackendRequest>): ClaudeCredits {
  return {
    async relieve() {
      const request = await requestBackend();
      const signal = AbortSignal.timeout(RELIEF_TIMEOUT_MS);
      type Answer = { account: string | null; key: string | null; key_saved_at: string | null; until: string | null };
      const { account, key, key_saved_at: keySavedAt, until } = await request<Answer>("POST", "/claude-relief", { signal });
      return account && key && keySavedAt && until ? { account, key, keySavedAt, until } : {};
    },
    async hasCredit() {
      const request = await requestBackend();
      return (await request<{ is_available: boolean }>("GET", "/claude-relief")).is_available;
    },
    async spent({ account, keySavedAt, usd, isRefused }) {
      const request = await requestBackend();
      await request("POST", "/claude-spend", { body: { account, key_saved_at: keySavedAt, usd, is_refused: isRefused } });
    },
  };
}

/** Bills a completion to the account Pi is switched to, or to an API key once all accounts are used up. */
export const completionBridge: CompletionBridge = createPiBridge({
  claudeCredits: backendClaudeCredits(async () => createBackendRequest(await loadToken())),
});
