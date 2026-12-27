/** What a run's events say of its end (`pi-events.ts`): whether it ended on the provider's rate limit. */
import { describe, expect, test } from "bun:test";
import { KEY_REFUSED_LIMIT } from "completion-bridge/api-credits-extension";
import { rateLimitError, type PiEvent } from "./pi-events.ts";

const assistantEnd = (usage: unknown): PiEvent => ({ type: "message_end", message: { role: "assistant", usage } });

const RATE_LIMIT_MESSAGE = '429 {"type":"error","error":{"type":"rate_limit_error","message":"This request would exceed the rate limit"}}';
const assistantError = (errorMessage: string): PiEvent => ({ type: "message_end", message: { role: "assistant", stopReason: "error", errorMessage, usage: {} } });

describe("rateLimitError", () => {
  test.each([
    ["a 429 error", [assistantError(RATE_LIMIT_MESSAGE)], RATE_LIMIT_MESSAGE],
    ["a rate_limit_error", [assistantError("rate_limit_error: slow down")], "rate_limit_error: slow down"],
    ["a refused API key", [assistantError(KEY_REFUSED_LIMIT)], KEY_REFUSED_LIMIT],
    ["another error", [assistantError("500 internal")], null],
    ["a 429 followed by a successful turn", [assistantError(RATE_LIMIT_MESSAGE), assistantEnd({})], null],
    ["no message_end", [{ type: "agent_start" }], null],
  ] as const)("%s", (_, events, expected) => {
    expect(rateLimitError(events)).toBe(expected);
  });
});
