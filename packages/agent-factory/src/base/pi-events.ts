/**
 * The events of an agent's run in Pi's shapes, and what they say of the run's answers.
 * - An engine thread's events come in these shapes too (`agents/thread-transcript.ts`)
 * - The rate limit is recognised here, below its readers: the rerun of a run (`agents/rate-limit-wait.ts`) and the
 *   provider events of a launch (`pool/launch-record.ts`) must agree on it
 */

/** One object of an agent's event stream. */
export type PiEvent = Record<string, unknown>;

export const RATE_LIMIT_PATTERN = /\b429\b|rate[ _-]?limit|too many requests/i;

export const isAssistantEnd = (event: PiEvent): boolean => event.type === "message_end" && (event.message as { role?: string } | undefined)?.role === "assistant";

/** The provider error the run's last assistant message ended on, null when it ended on none. */
function providerError(events: readonly PiEvent[]): string | null {
  const last = events.findLast(isAssistantEnd)?.message as { stopReason?: string; errorMessage?: unknown } | undefined;
  if (last?.stopReason !== "error") return null;
  return typeof last.errorMessage === "string" ? last.errorMessage : "the provider ended the answer on an error without a message";
}

/** The provider's rate-limit error that ended the run, null when it did not end on one. */
export function rateLimitError(events: readonly PiEvent[]): string | null {
  const error = providerError(events);
  return error !== null && RATE_LIMIT_PATTERN.test(error) ? error : null;
}
