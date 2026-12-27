# completion-bridge

The seam between genai-host and whatever runs its chat completions (Pi's SDK, the OMP gateway). It speaks OpenAI's chat-completions JSON as plain values: HTTP, SSE, tokens and the preview model pin stay in genai-host.

It is separate from harness-bridge, which runs agent threads: neither package imports the other.

## Entries

| Entry | Provides | May import |
|---|---|---|
| `completion-bridge` | The contract (`Completer`, `CompletionBridge`, the wire types, `CompletionError`) and `routeCompletions` | Nothing of Pi or OMP |
| `completion-bridge/pi` | `createPiBridge`: completions, model catalogue and provider quota over the Pi SDK. `renewLogin`: renews a login of Pi before Pi itself would. Signing in is not here: `harness-bridge/pi` provides it (`providerLogins`, `claudeAccountLogin`) | Pi SDK, `pi-usage-meters` |
| `completion-bridge/omp` | `createOmpBridge`: completions through `omp auth-gateway` | No Pi SDK |
| `completion-bridge/conformance` | `runConformance`, the `bun:test` suite every adapter passes | The root entry, `bun:test` |

- `Completer` is what every adapter implements: `complete` and `close`
- `CompletionBridge` adds `models`, `serves`, `usage` and `redeemUsageReset`: what genai-host holds

## Putting a bridge together

```ts
import { routeCompletions } from "completion-bridge";
import { createOmpBridge } from "completion-bridge/omp";
import { createPiBridge } from "completion-bridge/pi";

const addresses = { broker: "<host>:<port>", gateway: "<host>:<port>" }; // of OMP's two services
const bridge = routeCompletions({ pi: createPiBridge(), omp: createOmpBridge({ addresses }) });

const abort = new AbortController();
const result = await bridge.complete({ model: "anthropic/<id>", messages, stream: true }, abort.signal);
if (result.type === "stream") {
  for await (const chunk of result.chunks) {
    if ("error" in chunk) break; // a failure after the first chunk: always the last value, never thrown
  }
}
bridge.close();
```

- **Routing:** by model id only
  - `anthropic/*` goes to OMP when `createOmpBridge()` returned an adapter, everything else to Pi
  - A failing OMP call is not retried on Pi: its error reaches the caller
  - Catalogue and quota are always Pi's
- **Lazy:** creating a bridge starts no process and touches no network; the first call that needs them does, and a failed start is retried by the next call
- **Errors:** a failure before the first chunk rejects, for streams too, with one exception: a streamed request the provider refuses behind OMP (see the table below)
  - `CompletionError` carries the upstream's status, and its JSON error body when it sent one
  - Any other error is internal (a 500 for the caller)
- **Cancelling:** only the signal cancels the upstream call. A caller that stops iterating early must abort it

## How the adapters differ

| | Pi | OMP |
|---|---|---|
| Serves | Every completion not sent to OMP, plus `models`, `serves`, `usage`, `redeemUsageReset` | `anthropic/*` completions |
| Why it exists | Pi's registry, logins and token refresh, shared with Pi's threads | Sends subscription requests as OMP's own client, from when Pi's SDK counted as a third-party app |
| In genai-host | All completions | Not wired: its own login would not follow an account switch |
| Available | Always | Only with `omp` on `PATH` and its credential store; otherwise `createOmpBridge()` is `undefined` |
| Request | Mapped to Pi's SDK: clamps `reasoning_effort`, turns every `tool_choice` but `none` into `auto`, drops `temperature` while thinking | Forwarded unchanged, unknown fields included; OMP applies its own rules |
| Answer | `model` as requested; signed `thinking_blocks` | OMP's own `model`; no `thinking_blocks` |
| Streamed request the provider refuses (e.g. a 429) | Rejects with a `CompletionError` of that status | Returns a `stream`: a role-only chunk, then one last `StreamFailure` without a status, because OMP's gateway has already answered 200. It rejects only when the gateway itself answers non-2xx (malformed request, no credential, unknown model) or cannot be started or reached |
| Processes | None | Starts `omp auth-broker` and `omp auth-gateway`, reuses ones already listening; `close()` stops only its own. A broker that ended is started again before the next completion is sent. A gateway that refuses the connection (its starter ended, or it crashed) is started again and the request sent once more, once |

OMP's environment:

| Variable | Default | Meaning |
|---|---|---|
| `PI_CONFIG_DIR` | `~/.omp` | OMP's config dir, holds the credential store `agent/agent.db` |
| `GENAI_HOST_OMP_GATEWAY` | unset | `0` turns the adapter off |
| `GENAI_HOST_OMP_BROKER_BIND` | `addresses.broker` | Address of `omp auth-broker` |
| `GENAI_HOST_OMP_GATEWAY_BIND` | `addresses.gateway` | Address of `omp auth-gateway` |

This package holds no address of its own: a caller that uses OMP passes in `ompBroker` and `ompGateway` of `deploy/addresses.json`. genai-host does not.

## Adding an adapter

1. Implement `Completer` in `src/<name>/index.ts` behind a `create<Name>Bridge` function; engine types, ids and processes stay inside that folder
2. Add the entry `./<name>` to `exports` in `package.json`
3. In `test/<name>/`, write a `ConformanceSubject` (`src/conformance/subject.ts`): the adapter over a stubbed provider that plays the suite's scripted steps and records the calls it received
4. Run the suite from a test file there: `runConformance(subject)`
5. Extend `routeCompletions` in `src/route.ts`, which takes only `pi` and `omp`: accept the adapter and decide which model ids it gets, tested in `test/route.test.ts`
6. Wire it in `genai-host/src/gateway/completionBridge.ts`; until then production never uses it

- The stub fails the way the real provider does (its status, its error format), so the adapter's own mapping is what is tested
- A subject reaches loopback at most: no real binary, model, login or network
- The suite holds only what is true of every adapter. What one adapter alone does is tested in its own `test/<name>/`

## Checks

- In this folder: `bun run types` and `bun test`
- From the repository root: `factory/gates.sh packages` runs both for every package

## The Pi SDK

- `run-genai-host.sh` replaces `@earendil-works/pi-ai` and `pi-coding-agent` with the installed Pi's version at each start, because the SDK shares `auth.json` with that Pi
- They are declared as `*` here so this package resolves to that one copy: a pinned version could nest a second one that reads `auth.json` with another Pi version
- Never import other `@earendil-works` packages directly: their root copies may be of another version than the ones the SDK uses
