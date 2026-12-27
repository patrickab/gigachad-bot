// What a call does whose allowance is used up: another Claude account, an API key's credits, or Mistral's API budget.
// - Consumes the host's `ClaudeCredits` (it switches accounts and keeps the keys) and the quota for Mistral.
// - Provides `createRelief`: `relieve` and `spent` of the bridge, used by its own completions and by agents' Pi processes.
import type { ClaudeCredits, KeySpend, Relief, UsageReport } from "../contract";

/** Then the plan's allowance is tried again. */
const API_BUDGET_FOR_MS = 2 * 60_000;
const USED_UP_PERCENT = 100;

export type ReliefDesk = {
  relieve(provider: string): Promise<Relief | undefined>;
  hasCredit(provider: string): Promise<boolean>;
  spent(spend: KeySpend): Promise<void>;
};

/** Whether Anthropic refused an API key because its credits are gone or a spend limit set in the Console is reached. */
export function isCreditGone(errorMessage: string | undefined): boolean {
  return /credit balance is too low|reached your (?:specified )?(?:workspace )?API usage limits/i.test(errorMessage ?? "");
}

/** Whether Anthropic refused the API key of a call: no credit left, or the key is wrong, revoked or not permitted. */
export function isKeyRefused(errorMessage: string | undefined): boolean {
  return isCreditGone(errorMessage) || /^40[13]\b/.test(errorMessage ?? "");
}

export function createRelief(readMistral: () => Promise<UsageReport | undefined>, claudeCredits?: ClaudeCredits): ReliefDesk {
  async function mistralRelief(): Promise<Relief | undefined> {
    const limits = (await readMistral())?.limits ?? [];
    // Only a used-up plan moves on to paid calls: Mistral also answers 429 to too many calls at once
    const isPlanUsedUp = limits.some(({ window, usedPercent }) => window !== "api" && usedPercent >= USED_UP_PERCENT);
    const hasBudget = limits.some(({ window, usedPercent }) => window === "api" && usedPercent < USED_UP_PERCENT);
    if (!isPlanUsedUp || !hasBudget) return undefined;
    return { isApiBudget: true, until: new Date(Date.now() + API_BUDGET_FOR_MS).toISOString() };
  }

  return {
    async relieve(provider) {
      if (provider === "mistral") return mistralRelief();
      if (provider === "anthropic" && claudeCredits) return claudeCredits.relieve();
      return undefined;
    },
    async hasCredit(provider) {
      if (provider === "mistral") return (await mistralRelief()) !== undefined;
      return provider === "anthropic" && claudeCredits !== undefined && claudeCredits.hasCredit();
    },
    spent: async (spend) => claudeCredits?.spent(spend),
  };
}
