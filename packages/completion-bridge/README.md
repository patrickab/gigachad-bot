# completion-bridge

The seam between genai-host and whatever runs its chat completions (Pi's SDK). It speaks OpenAI's chat-completions JSON as plain values: HTTP, SSE, tokens and the preview model pin stay in genai-host.

It is separate from harness-bridge, which runs agent threads: neither package imports the other.

## Entries

| Entry | Provides | May import |
|---|---|---|
| `completion-bridge` | The contract (`Completer`, `CompletionBridge`, the wire types, `CompletionError`) | Nothing of Pi |
| `completion-bridge/pi` | `createPiBridge`: completions, model catalogue and provider quota over the Pi SDK. `renewLogin`: renews a login of Pi before Pi itself would. Signing in is not here: `harness-bridge/pi` provides it (`providerLogins`, `claudeAccountLogin`) | Pi SDK, `pi-usage-meters` |
| `completion-bridge/api-credits-extension` | Pi extension for agents' own Pi processes: a call refused for its limit goes on as genai-host's `/v1/relief` says, and its cost goes to `/v1/spend` | Pi SDK (types only) |

- `Completer` is one operation, `complete`: what a caller that only runs completions needs
- `CompletionBridge` adds `models`, `serves`, `usage`, `redeemUsageReset`, `relieve` (how a call refused for its limit goes on), `hasCredit` (whether paid credit takes over now) and `spent` (what a call on an API key cost): what genai-host holds
- `createPiBridge({ claudeCredits })`: the host's Claude accounts and API keys, asked after a 429 of Anthropic. Without it such a call fails; Mistral's API budget needs no host

## Using a bridge

```ts
import { createPiBridge } from "completion-bridge/pi";

const bridge = createPiBridge();
const abort = new AbortController();
const result = await bridge.complete({ model: "anthropic/<id>", messages, stream: true }, abort.signal);
if (result.type === "stream") {
  for await (const chunk of result.chunks) {
    if ("error" in chunk) break; // a failure after the first chunk: always the last value, never thrown
  }
}
```

- **Lazy:** creating a bridge starts no process and touches no network; the first call that needs them does, and a failed start is retried by the next call
- **Errors:** a failure before the first chunk rejects, for streams too
  - `CompletionError` carries the upstream's status
  - Any other error is internal (a 500 for the caller)
- **Cost:** a completion's `usage.cost_usd` is what Pi counted for the call, in dollars
- **Cancelling:** only the signal cancels the upstream call. A caller that stops iterating early must abort it
- **Request:** mapped to Pi's SDK: clamps `reasoning_effort`, turns every `tool_choice` but `none` into `auto`, drops `temperature` while thinking

## Checks

- In this folder: `bun run types` and `bun test`
- From the repository root: `factory/gates.sh packages` runs both for every package

## The Pi SDK

- `run-genai-host.sh` replaces `@earendil-works/pi-ai` and `pi-coding-agent` with the installed Pi's version at each start, because the SDK shares `auth.json` with that Pi
- They are declared as `*` here so this package resolves to that one copy: a pinned version could nest a second one that reads `auth.json` with another Pi version
- Never import other `@earendil-works` packages directly: their root copies may be of another version than the ones the SDK uses
