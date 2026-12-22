# Pi in gigachad

What still holds from the move from OMP to Pi: the completion gateway, the lasting decisions and the Pi extensions gigachad relies on. Decision and rationale: [ADR 0003](adr/0003-pi-as-agent-runtime.md). Pi sessions themselves run as agent threads in harness-bridge's Pi engine service, the only engine of development and production, driven through pi-host's engine bridge: [architecture](architecture.md#pi-tabs). Running the engine, the threads store and the thread move: [deployment](deployment.md).

## Shape

```text
browser (features/pi, features/threads)
  -> backend /api/threads/*, /api/pi/* (host access)
       -> pi-host (Bun, loopback, bearer token)
            /v1/*, /usage      completion gateway (pi-ai, Pi's model registry and auth.json)
            /engine/*          engine bridge -> Pi engine service (Pi threads per role, roles/*.role.md)
                               + threads store (moved and frozen threads of the retired t3 engine)
            MCP tool server    tools roles list as serverTools
            /health            {ok, piVersion}
normal chats, LearnHarness -> gateway
```

- pi-host runs no Pi session and no factory action: threads run in the Pi engine's own unit, the backend runs the factory CLI
- The retired t3 engine still runs only as the thread move's source, until it is deleted; no runtime path of pi-host, the backend, the frontend or agent-factory connects to it
- Threads store (`~/.local/state/gigachad-bot/threads`, `pi-host/src/engine/threadsStore.ts`): written only by the thread move, read only by pi-host's engine
  - Moved thread: a t3 thread a Pi session continues, under its old id as an alias of the Pi session id
  - Frozen thread: every other t3 thread, listed and readable, never run or changed
- Thread move: `bun src/engine/moveThreads.ts` in `pi-host/`, idempotent; `redeploy.sh` runs it before every production pi-host restart
- Pi credentials are host secrets: `src/lib/host_access.py` blocks `~/.pi/agent/auth.json` and the pi-host token; the LearnHarness unit hides both (`run-learnharness.sh`)
- Old Pi and OMP session files stay where they are; interactive ones are imported as threads on demand, factory ones are read as read-only transcripts

## Decisions

| # | Decision |
|---|---|
| D6 | The backend is the gatekeeper: only `src/lib/pi_host.py` knows pi-host (`lib/engine.py` reuses its plumbing), host access gates `/api/pi/*` and `/api/threads/*`, the browser never reaches pi-host |
| D7 | The UI renders Pi natively (`features/pi/`, `features/threads/`): no iframe, overlay or postMessage protocol |
| D8 | Normal chats keep the completion API, served by the pi-host gateway through an OpenAI-compatible client |
| D12 | Factory agent definitions live in `.factory/agents/` |
| D13 | Only Anthropic (subscription) and API-key providers. No Codex |
| D15 | No GitHub tool port. Agents use `gh` through bash |
| D16 | The gateway serves only providers Pi knows. A model on a provider Pi cannot serve fails at send with a clear error. Ollama runs through a Pi custom provider generated from `ollama list`; the app does not autostart `ollama serve` |
| D17 | Sandboxed Pi (AiB one-shot runs) and the Pi engine's threads get a gateway-only token, accepted only on `/v1/*`, never the full pi-host token |
| D18 | The Pi engine is the only engine; there is no engine choice. The backend and frontend follow the harness catalog's capabilities and `unsupported` rejections, never an engine name; the model picker offers Pi engine models only, and a stored Claude harness choice maps to Pi's `anthropic/<slug>` |
| D19 | pi-host serves the Pi engine composed with the threads store: moved threads keep their old ids as aliases of Pi session ids, frozen threads are served from stored transcripts. The translation sits at that lowest boundary, so no store re-keys rows and the backend's thread ids never change |
| D20 | Only the thread move reads t3, through its running API and read methods only, and nothing writes it: a second reader of t3's sqlite would be an untested reader of a foreign format |
| D21 | Thread setup versions live in `thread-config-versions.pi.json`, not t3's file: a version recorded while t3 served a thread would mark its setup applied although its Pi session never got it |
| D22 | One Pi engine service per host for development and production, as its own unit, never left to pi-host's `connectPi`: a service pi-host starts lives in pi-host's cgroup and would end agents' turns on every pi-host restart or redeploy |
| D23 | The service is started only through `connectPi` (harness-bridge's documented way), by a pi-host keeper the unit runs; nothing names a path below harness-bridge's `src/pi`, whose internals change without notice. The keeper reconnects every 15 s (restart after a crash, replacement of an older idle service) and the unit stops only the keeper (`KillMode=process`), so restarting the unit to load a new harness-bridge ends no turn |
| D24 | One threads store per host (`~/.local/state/gigachad-bot/threads`), and `redeploy.sh` runs the idempotent move before every production pi-host restart instead of once: t3, the Pi engine service and Pi's marks are shared by development and production, and a re-run picks up threads created on t3 after the development move |
| D25 | A moved supervisor thread keeps its old id as its factory session (waves, binding files, tokens) and binds its grant with the Pi session id as `engineSession`; it gets that grant at its first turn on Pi |

## Gateway

- **Credentials:** `ModelRuntime.create()` from `@earendil-works/pi-coding-agent`, the same version as the installed Pi (`run-pi-host.sh` installs the SDK of `pi --version` at each start): Pi's registry, `auth.json` locking and token refresh, shared with the Pi engine's threads. `pi-ai` alone has no file-backed store. The same runtime serves `/usage`
- **Tools:** OpenAI JSON Schema passes through unchanged, no TypeBox. `tool_choice` supports only `auto` and `none`, `required` or a named function degrade to `auto`. `temperature` is dropped while thinking is on
- **Thinking:** `reasoning_effort` is clamped per model. `/v1/models` lists each model's `thinking_levels`. Signed `thinking_blocks` go out next to `reasoning_content` (a stream chunk with blocks only also carries `reasoning_content: ""`, LiteLLM drops it otherwise). `src/lib/toolcalling.py` must collect `delta.thinking_blocks` and send them back, else turns after a tool call run without thinking
- **Errors:** upstream status is parsed from `pi-ai`'s error text and kept (400, 404, 429). The first stream event is awaited so an early error gets a real status. `Retry-After` is lost, `pi-ai` does not retry
- **Models:** filtered to D13's providers, the runtime otherwise lists every provider with a key in the environment
- **Threads:** every role loads `pi-host/extensions/gateway-provider.ts`, which registers provider `gateway` (the gateway's `/v1/models` minus providers the thread runs itself: Anthropic login, `ollama`), so threads reach other providers without their keys
- **Subscription identity:** `pi-ai` alone sends the OAuth token as a third-party client ("Third-party apps now draw from extra usage"), so `anthropic/*` chat completions go through the OMP gateway (`pi-host/src/gateway/omp.ts`): `omp auth-gateway` shapes them as OMP did. pi-host starts `omp auth-broker` (127.0.0.1:8765) and `omp auth-gateway` (127.0.0.1:4000) on first use, reuses ones already listening and stops its own on exit. `/v1/models` and every other provider stay on Pi. Inactive without `omp` on PATH and `~/.omp/agent/agent.db`. `PI_HOST_OMP_GATEWAY=0` opts out, `PI_HOST_OMP_BROKER_BIND` / `PI_HOST_OMP_GATEWAY_BIND` move the ports
- Bun's idle timeout is off (`idleTimeout: 0`), else silent non-stream turns are cut
- Tests use `pi-ai`'s faux provider, never a real model

## Extensions

| Extension | Use |
|---|---|
| `files` (`pi-extensions/files.ts`) | `/files` picks a file the branch edited or wrote. In a thread it sends the custom message `open-file` (`details.path`), which reaches the thread as a `pi.custom/open-file` item; the thread view opens the file in the tab's file panel when the item arrives live and shows a row that opens it again. In the TUI it hands the terminal to `$EDITOR` |
| Video paste (`~/.pi/agent/extensions/video-paste.ts`) | Turns an `@…/pastes/<video>` mention into frames picked at scene changes (ffmpeg) plus metadata and emits a `video-preview` custom message; the file arrives through `POST /api/pi/pastes` |
| `pi-usage-meters` | pi-host depends on it (pinned, not installed in Pi). pi-host's `/usage` reads every configured provider's quota itself with the core's `tokenFor`/`getJson`: Anthropic's `GET /api/oauth/usage` (OAuth only; session -> `5h`, weekly -> `7d`, a model-scoped weekly limit keeps its model label) and Mistral's `GET /v1/billing/budget` with the stored API key (the Vibe Code budget's windows keep their names, the API budget is one `api` window; both reset monthly, `usage_percentage` is 0-100). One process-wide 60 s cache over the whole answer; a provider without a credential has no report, one whose endpoint refuses carries `error`. The backend keeps its stale-report fallback, now per provider (429s carry no numbers) |
| JS tool | Pi's built-in `codemode` package (`defaultTools`) |

- Pi extension toasts (`notify`) and status lines (`setStatus`) do not reach threads yet: harness-bridge does not expose them (a follow-up)

## Open risks

- The `/api/oauth/usage` and `/v1/billing/budget` endpoints are undocumented.
- `Retry-After` is lost in the gateway; `pi-ai` does not retry.
- Subscription chat completions depend on the `omp` binary and `~/.omp/agent/agent.db` (Gateway, "Subscription identity").
- Pi is not pinned: `run-pi-host.sh` installs the Pi SDK of the version `pi --version` names at every start; `redeploy.sh` restarts pi-host when `pi --version` changes.

## Future

- Session lineage for sessions spawned from a session (AiB tasks).
- Private input: a form that writes a secret to a file without it entering the conversation.
- Remote machines (e.g. the GPU servers `cool-frog`/`cube1`): credentials stay local, the remote Pi uses the local gateway through a reverse tunnel; transport an SSH tunnel like the remote OCR/Ollama tunnels (`.docs/remote-inference.md`).

## Considered and rejected

- **A pi-web plugin adapter** to reuse community plugins: the pi-web.dev ecosystem has about 20 packages (hundreds to about 2k monthly downloads each, few authors), its host API (Lit renderers, panels, server capabilities) is large, and its plugins carry pi-web's look. The value sits in Pi packages, which already run inside Pi threads.
