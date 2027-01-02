# Private deployment: Tailscale Serve, optionally Vercel

## Deployment model

- Every host serves its own UI and `/api` at one private HTTPS origin, `https://<name>.<tailnet>`, and owns its threads, files and database. Hosts share code through `origin/master`, no state.
- Vercel can serve the same UI at a second origin (section 3).

| Boundary | Contract |
| --- | --- |
| Host UI | `src/backend/ui.py` serves `ui/current` of the state folder, built by `redeploy.sh`, compressed by `scripts/compress_ui.py` |
| Vercel | Serves the frontend's static export (`src/frontend/out/`), no Next server, not an API proxy |
| Browser | Calls the private API directly. Requires Tailnet enrollment and ACL permission |
| Backend | Binds loopback. Never Funnel, never a public fallback |
| Production isolation | Separate code worktree and PostgreSQL container/volume |
| Shared state | Development and production share the default Documents/PDF mirror, not PostgreSQL data. Code rollback does not roll back state |

## Values to choose

| Placeholder | Meaning |
| --- | --- |
| `<tailnet-hostname>` | `<name>.<tailnet>` of the [machine file](#2-describe-the-machine), e.g. `gigachad-backend.example-1234.ts.net` |
| `<vercel-production-origin>` | Exact HTTPS production origin, no path or trailing slash |
| `<vercel-preview-origin>` | Exact preview origin, authorized only while testing |

- Split-origin API base: `https://<tailnet-hostname>/api`.
- Paths, in the deploying user's shell:

```bash
REPO="$HOME/git/gigachad-bot"
PROD="$HOME/git/gigachad-bot-prod"
ENV="${XDG_CONFIG_HOME:-"$HOME/.config"}/gigachad-bot/env"
```

- Ports and loopback addresses: `deploy/addresses.json` defines them, the same on every machine. The numbers in this runbook are copies for reading; change one there, then in the systemd units, which keep literals (a test compares them).

## Bring up a new machine

Follow the steps in order. Each says what is specific to a new machine and links to the section with the details.

### 1. Join the tailnet

- [Install and join Tailscale](#install-and-join-tailscale-arch--omarchy). The name given to `--hostname` is the machine's node name.
- Without a tailnet, skip this step and step 6: the app then answers on loopback only.

### 2. Describe the machine

- File: `${XDG_CONFIG_HOME:-$HOME/.config}/gigachad-bot/machine.yaml`. It and each of its entries are optional: what is missing has a default.
- For a machine in a tailnet:

  ```yaml
  name: gigachad-backend
  tailnet: example-1234.ts.net
  ```

  - `tailnet`: the tailnet's DNS name without the node. Unset means the machine has no tailnet address.
  - `name`: must be the node name in the tailnet. Leave it out only when the host name (up to its first dot, lower-cased) is that name.
  - `tailscale status --self --json | jq -r .Self.DNSName` prints both as `<name>.<tailnet>.`
- Derived from the two, so not to be set anywhere:
  - The address of the factory previews; `GIGACHAD_PREVIEW_URL` only overrides it
  - The one tailnet host name the backend and the preview gate answer to unlisted. When the file is refused or `bun` is missing, they start without it and log why
  - The host name the repo map's explorer accepts; `REPO_MAP_ALLOW_HOST` only overrides it
  - The origins from which the development frontend loads its assets
- `GIGACHAD_CORS_ORIGINS` (step 4) is not derived, except for production's own origin, which `run-backend.sh` adds.
- Check the result, every setting with its value and source: `scripts/machine-settings.sh`, from a checkout (step 3). It needs `bun`.
- After a change of `name` or `tailnet`, restart the units of step 5.
- The other entries (cores, agent slots, app memory): [`packages/machine-settings/README.md`](../packages/machine-settings/README.md).

### 3. Create the two checkouts

| Checkout | Path | Runs |
| --- | --- | --- |
| Main | `~/git/gigachad-bot` | Development, the explorer |
| Production | `~/git/gigachad-bot-prod` | Production |

- The paths are a fixed convention on every machine, not a setting: the units and `redeploy.sh` rely on them.
- Clone the main checkout, then [create the production worktree](#create-the-production-worktree) from it:

  ```bash
  git clone https://github.com/patrickab/gigachad-bot.git "$REPO"
  ```

### 4. Provide secrets and configuration

| File | Holds | Format | Loaded by |
| --- | --- | --- | --- |
| `~/.secrets` | Every credential | `export NAME=value`, sourced by Bash | Backend and genai-host, before `$ENV`: its values win, without a message |
| `$ENV` | Configuration, and the provider keys agent threads need | Literal `NAME=value` | Backend, genai-host, and the Pi engine's unit |

- **A key belongs in `~/.secrets`.** The one exception: the Pi engine, which runs the agent threads, never loads that file (`run-pi-engine.sh`). A provider key that threads take from the environment must be in `$ENV` too.
  - Change such a key in both files: with two different values, chats and threads use different keys.
  - A login stored in Pi's `auth.json` needs neither file.
  - The shell commands of all agent threads do not see these keys; their Pi processes do. This holds from the next start of the engine service on: one started by an older version still shows them.
  - A script such a command runs that needs a key reads that one from `~/.secrets`.
- `$ENV` must exist: the production units name it and do not start without it. Keys and rules: [Create the shared runtime configuration file](#create-the-shared-runtime-configuration-file).
- `GIGACHAD_CORS_ORIGINS` is the owner's explicit list of pages that may call the backend. It must name every address the app is opened from, also one that serves page and API together. It needs `https://<tailnet-hostname>:8447` for development over the tailnet: without it every request with an `Origin` from that page is answered 403, and its terminals are refused.
  - It also decides under which host names the app may be opened. The backend and the preview gate answer any other host with 403. Known without an entry: loopback and `<name>.<tailnet>` of the machine file.
  - A bare LAN or tailnet IP address, or the machine's short name, is refused until its address is listed.
- Databases: `"$REPO/scripts/setup-postgres.sh"` creates the development one and saves `POSTGRES_PASSWORD_DEV`. Add a `POSTGRES_PASSWORD_PROD` of your choice before production's first start. See [Database setup](database-setup.md).
- Agents need the [code sandbox](#provision-the-code-sandbox) and the dependencies of the [agent factory](#provision-the-agent-factory).

### 5. Install the units

| Units | Installed from | With |
| --- | --- | --- |
| `gigachad-bot`, `gigachad-bot-genai-host`, `gigachad-bot-pi-engine`, `gigachad-bot-preview-gate`, `gigachad-bot-catch-up.timer`, `gigachad-bot-backup.timer` | Production checkout | `deploy/install-systemd-service.sh` |
| `gigachad-bot-dev` (runs `run.sh`) | Main checkout | `deploy/install-systemd-service.sh --development` |
| `repo-map-explorer` | Main checkout | A link to the unit file |

1. Production: [Provision the systemd services](#provision-the-systemd-services), then `systemctl --user start gigachad-bot-preview-gate.service`. Start it before development: `run.sh` starts a gate of its own when none listens yet, and both use the same port.
2. Development. The drop-in names the Tailscale login that owns the terminal sessions the development backend adopts. It stays on the machine, never in the repository, and wins over a `GIGACHAD_SESSION_OWNER_LOGIN` in `$ENV`:

   ```bash
   "$REPO/deploy/install-systemd-service.sh" --development
   dropin="${XDG_CONFIG_HOME:-"$HOME/.config"}/systemd/user/gigachad-bot-dev.service.d"
   mkdir -p "$dropin"
   printf '[Service]\nEnvironment=GIGACHAD_SESSION_OWNER_LOGIN=%s\n' '<your Tailscale login>' > "$dropin/session-owner.conf"
   systemctl --user daemon-reload
   systemctl --user start gigachad-bot-dev.service
   ```

3. Explorer (its behaviour and logs: [`repo_map/README.md`](../packages/memory-store/ts/repo_map/README.md), "Explorer service"):

   ```bash
   ln -s "$REPO/packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service" "${XDG_CONFIG_HOME:-"$HOME/.config"}/systemd/user/"
   systemctl --user daemon-reload
   systemctl --user enable --now repo-map-explorer.service
   ```

### 6. Publish the Tailscale Serve routes

The HTTPS ports are `tailnetPorts` in `deploy/addresses.json`. Serve keeps the routes across reboots.

| Route | HTTPS port | Target |
| --- | --- | --- |
| Production backend | 443 | `127.0.0.1:8002` |
| Preview gate | 8445 | `127.0.0.1:30185` |
| Development, `/` | 8447 | Frontend, `127.0.0.1:2999` |
| Development, `/api` | 8447 | Backend, `127.0.0.1:8001/api` |

```bash
"$PROD/deploy/tailscale-serve.sh" 8002
"$PROD/deploy/tailscale-serve.sh" 30185 8445
# Development has two paths on one port, which the helper cannot make
tailscale serve --bg --https=8447 http://127.0.0.1:2999
tailscale serve --bg --https=8447 --set-path=/api --accept-app-caps=gigachad.local/cap/host http://127.0.0.1:8001/api
tailscale serve status
```

- The repo map explorer has no login of its own, so it gets no route: the app's repo map shows its data, which needs host access.
- Permit port 8447 in the tailnet's ACLs to your own devices only: the development backend treats a request without a Tailscale login as the local user, with host access.
- Grant your login [host access](gigachad-network.md#host-access).

### 7. Verify

- Production: [Verify the deployed path](#5-verify-the-deployed-path).
- UI: `"$PROD/redeploy.sh"` builds it on the first run, then `https://<tailnet-hostname>/` opens the app.
- Network: the host shows as reachable in the other hosts' settings, "gigachad network", and in the composer's host button.
- Development: `https://<tailnet-hostname>:8447` opens the app and its chats load.
- Explorer: a click on the repository's name in a session's composer opens the repo map, and its Map view draws the graph.

## 1. Prepare the private host

### Install and join Tailscale (Arch / Omarchy)

Use the Arch package; the universal installer may not recognize Omarchy.

1. Install and join:

   ```bash
   sudo pacman -Syu tailscale
   sudo systemctl enable --now tailscaled
   sudo tailscale up --hostname=<name>
   sudo tailscale status
   ```

2. Complete login. Permit intended devices through Tailnet ACLs.
3. Enter the node name and the tailnet in the [machine file](#2-describe-the-machine). Enable HTTPS certificates when prompted.

### Create the production worktree

1. Keep development at `$REPO`. Create production from `origin/master`:

   ```bash
   git -C "$REPO" fetch origin master
   git -C "$REPO" worktree add --track -b production "$PROD" origin/master
   ```

2. Fetch over HTTPS, push over SSH (the settings menu's redeploy runs without an SSH agent):

   ```bash
   git -C "$REPO" remote set-url origin https://github.com/patrickab/gigachad-bot.git
   git -C "$REPO" remote set-url --push origin git@github.com:patrickab/gigachad-bot.git
   ```

3. For each reviewed update:

   ```bash
   git -C "$PROD" fetch origin master
   git -C "$PROD" merge --ff-only origin/master
   cd "$PROD" && uv sync --python 3.12 --locked --no-dev
   ```

- **Never use `run.sh` in production**: it installs dev dependencies, starts reload mode and a development frontend.
- Services do not resync Python on restart.
- PDFs are parsed locally, the first extraction downloads MinerU's models (about 2 GB) to `~/.mineru`. Leave `MINERU_SERVER_URL` unset unless you intend remote OCR.
- MinerU (PDF parsing) has an environment of its own, `src/heavy_jobs/.venv` (about 1.4 GB), with its own `pyproject.toml` and `uv.lock`, so its pins never hold the app's back.
  - Install or repair it in the root of the main or production checkout: `uv sync --locked --project src/heavy_jobs`. Both checkouts have their own; task, session and preview worktrees get none.
  - Every backend start runs this in the background, a deploy when `src/heavy_jobs/` changed (a full deploy always). A failed install is reported and stops neither.
  - A missing or outdated environment shows where the job is used: a chat's PDF and the open PDF view report an error that names the install command. After installing, the next attempt works without a restart.
- Dictation runs `voxtype transcribe` on the backend host and uses that user's voxtype config (`~/.config/voxtype/config.toml`). Without voxtype on `PATH` the mic button answers 503.
- **Never set `GIGACHAD_BASE_DIR`** in production artifacts: keep the shared default Documents mirror.

### Dependency supply chain

- Install from `uv.lock` and `src/heavy_jobs/uv.lock` (`uv sync --locked`), `src/frontend/package-lock.json` (`npm ci`) and `bun.lock` (`bun install --frozen-lockfile` in the root: genai-host, `packages/*` and the C4 service).
- Development launchers repair a missing/outdated `uv.lock` or frontend lock with `uv lock` (without `--upgrade`) or `npm install --package-lock-only`, then retry installation once; an outdated `bun.lock` stops them. Review and commit regenerated locks with their manifests.
- Production never regenerates locks; any other installation failure stops startup.
- `run.sh` syncs Python once and exports `GIGACHAD_DEPS_SYNCED=1`, so `run-backend.sh`/`run-frontend.sh` skip their own sync (it would race on the shared venv).
- Default groups (`dev`, `sandbox-plot`) come with every `uv sync` and `uv run`; production's `--no-dev` drops only `dev`, so `polars` stays.
- `pyproject.toml` requires uv 0.13+ (`required-version`): an older uv refuses rather than rewriting `uv.lock`.
- The launchers of genai-host, the Pi engine and the backend each bring the bun workspace up to date when `bun.lock` or a manifest is newer than the root's `node_modules`, one at a time and under the checkout's `packages.lock` (`install_workspace_deps` in `deploy/lib.sh`).
- The development frontend's install (`src/backend/install_deps.py`) runs `npm ci` only when `package.json`, the lock or `.npmrc` changed since the last successful install (stamp: `node_modules/.gigachad-npm-inputs.sha256`).
- `run.sh` restarts only the frontend when it crashes or its dependencies changed (a commit to the npm inputs, or a replaced `node_modules`), and each start installs them: Next breaks when its packages change underneath it.
- Keep the seven-day release cooldown (`exclude-newer`, the frontend `.npmrc`'s `min-release-age`, `minimumReleaseAge` in `bunfig.toml`) and disabled install scripts (`ignore-scripts`, `ignoreScripts`).
  - Bun and npm apply the cooldown when they resolve a version; an install from the lock takes what it names.
  - One exception: `run-genai-host.sh` installs the SDK of the Pi on the machine without the cooldown (`--minimum-release-age=0`), with the dependencies Pi pins; a version range `bun.lock` does not hold yet also takes the newest release. Pi updates itself on release day, and both must read the same credentials and model files. Install scripts stay disabled there too.
  - Review required scripts before running them explicitly.
- Cooldown and automated lock resolution do not replace security review. Review Dependabot diffs for every lock.

### Create the shared runtime configuration file

| File | Contents |
| --- | --- |
| `$ENV` | Shared development/production configuration. Nonsecret, except [provider keys agent threads need](#4-provide-secrets-and-configuration) |
| `~/.secrets` | Backend credentials as `export NAME=value`: provider keys, `BRAVE_API_KEY`, `POSTGRES_PASSWORD_DEV`, `POSTGRES_PASSWORD_PROD` |

```bash
install -d -m 0700 "$(dirname "$ENV")"
umask 077
${EDITOR:?Set EDITOR} "$ENV"
chmod 0600 "$ENV"
```

- `$ENV` format: literal, untrimmed `NAME=value` records. `=` allowed inside values; whitespace-only lines and `#` comments allowed.
- **No** `export`, quotes, expansion or command substitution in `$ENV`.
- Loader semantics: no evaluation, malformed records rejected, inherited variables win.
- The backend and genai-host source `~/.secrets` first; its values win without entering the systemd manager. The Pi engine loads `$ENV` only.

Example (substitute your production origin):

```dotenv
GIGACHAD_CORS_ORIGINS=<vercel-production-origin>,http://127.0.0.1:2999,http://localhost:2999
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

| Variable | Rule |
| --- | --- |
| `GIGACHAD_CORS_ORIGINS` | Required, exact origins. Production rejects `*` and empty lists. The hosts of the list are also host names the backend and the preview gate may be opened by, besides loopback and `<name>.<tailnet>` of the machine file: a bare LAN or tailnet IP address, or the machine's short name, is refused (403) until listed. The preview gate reads the list at its start too: restart both units after a change. Exact origins enable credentialed CORS: a startup read timing out (15 s) switches later API calls to credentialed requests on a separate Chrome connection pool, recovering from a dead HTTP/2 connection Tailscale Serve dropped (tailscaled logs `packet was not handled`) |
| `GIGACHAD_ALLOWED_LOGINS` | Tailscale logins without host access that may use the app, comma-separated. Every other tailnet login is refused (403) and gets no account; unset admits only logins with host access. Per host. Restart the backend after a change |
| `NEXT_PUBLIC_API_BASE` | Public, build-time: set it in Vercel (section 3), not here. Development finds its backend without it, and a loopback value breaks the page when it is opened over the tailnet |
| `OLLAMA_BASE_URL` | Only for Ollama |
| `MINERU_SERVER_URL` | Optional remote OCR |
| `GIGACHAD_SESSION_OWNER_LOGIN` | The Tailscale login whose user owns the threads the sweep adopts: unowned terminal sessions the Pi engine knows and does not call hidden (a factory agent's is), in development and production; never engine-created threads, which may be the other instance's: every backend appends the ids of the threads it creates to `~/.local/state/gigachad-bot/created-threads`, shared by both instances, and adoption skips them; threads created before that file existed are adopted. Development defaults it to `GIGACHAD_DEV_USER`; production never defaults it, so it must be in the environment file for terminal sessions to appear. Unset or without a user row yet, nothing is adopted and the backend warns once |

- URLs and model names are configuration, not credentials. Web searches run in genai-host: their API keys must never reach the browser.

### Provision thread secret requests

- The backend answers a thread's secret request (`POST /api/threads/{id}/secrets/{requestId}`) by resolving the reference (`bw://<item>/<field>` or `op://<vault>/<item>/<field>`) with the `bw` or `op` CLI. The value never reaches the browser or a stored item.
- Without credentials for the CLI in use, every answer fails with 422.
- The CLIs inherit the backend's environment (`run-backend.sh` sources `~/.secrets`, then `$ENV` through `deploy/load-env.sh`). These are credentials: put them in `~/.secrets` as `export NAME=value`, never in `$ENV`.
- Install `bw` and/or `op` on the backend unit's `PATH`, for the service user.
- Bitwarden: `export BW_SESSION=<output of bw unlock --raw>`. The session ends when the vault locks: renew the value and restart the backend.
- 1Password: `export OP_SERVICE_ACCOUNT_TOKEN=<token>` (non-interactive, preferred), or `OP_SESSION_<account>` from a signed-in `op`.
- Passkeys of agents (`src/lib/threads/passkeys.py`) lie in items of their own: with 1Password in a vault named `gigachad`, which the service account needs read and write access to; with Bitwarden in the account `bw` is logged in to. Agents share the service user, so an approval is no hard boundary: log `bw` in to an account that holds only what agents may use.
- Check the credentials as the service user: `bash -c 'source ~/.secrets; bw get item <item> >/dev/null'` or `bash -c 'source ~/.secrets; op read op://<vault>/<item>/<field> >/dev/null'` exits 0.
- Check the running backend has them, without printing values (the unit's `MainPID` is the `run-backend.sh` wrapper, whose environment predates `~/.secrets`: read the uvicorn process): `tr '\0' '\n' < /proc/$(pgrep -f -o 'uvicorn src.backend.server:app')/environ | grep -c '^\(BW_SESSION\|OP_SERVICE_ACCOUNT_TOKEN\|OP_SESSION_\)'` prints at least 1. Restart the backend after any change.

### Provision the systemd services

1. Install the units (backend, genai-host, others) without starting them; enable lingering so services survive logout and start at boot:

   ```bash
   "$PROD/deploy/install-systemd-service.sh"
   loginctl enable-linger "$USER"
   ```

   The installer must validate the production runners and the venv's Uvicorn.

2. Only once configuration is ready, start and check:

   ```bash
   systemctl --user start gigachad-bot-pi-engine.service gigachad-bot-genai-host.service gigachad-bot.service
   systemctl --user status gigachad-bot.service gigachad-bot-genai-host.service
   curl --fail --show-error http://127.0.0.1:8002/healthz
   ```

`gigachad-bot.service`:

- Runs `run-backend.sh --prod`: loads credentials/config, starts or reuses production PostgreSQL, serves loopback Uvicorn without reload.
- Keep restart handling and stop timeout. `run-backend.sh` fails whenever the backend or a helper service ends unasked, also when uvicorn itself exits 0 after a failed startup; systemd then starts it again every 5 s until it stays up.
- Runs the factory CLI per call (`src/lib/factory_client/factory_cli.py`), so the unit has genai-host's `PATH` (`~/.local/bin/factory`, mise shims for `pi`, linuxbrew for `bun`; `run-backend.sh` adds the venv in front) and, like genai-host's unit, no `NoNewPrivileges`, `PrivateTmp` or `UMask`: the runners it starts inherit them and `systemd-run --scope` does not undo them.
- Every program it starts for a user (factory CLI, `!` commands, terminals, Neovim, Jupyter, plugins) gets its environment without its database and service variables (`BACKEND_ONLY_ENV` in `src/lib/foundation/process_owner.py`). `!` and `!!` commands and the factory's runners get still less: only what `packages/harness-bridge/src/handedOnEnvironment.json` lists.
- A backend restart (deploy, crash, dev reload) loses a factory call in flight: the caller gets no answer, the CLI is killed with the unit (a dev reload leaves it to finish unanswered). Runners already started live on in their own systemd scope; one started without a scope (no user manager reachable) sits in the backend's cgroup and dies with it.
- **Never bind FastAPI to a LAN, Tailnet or wildcard address.**
- Starts after `gigachad-bot-genai-host.service`, reaching it via `GIGACHAD_GENAI_HOST_URL=http://127.0.0.1:8301`, set in its unit, **not** in `$ENV`: development's genai-host holds the default `127.0.0.1:8300`.
- Starts the stateless LikeC4 service, points `C4_SERVICE_URL` at it, stops it on exit; a start first installs the bun workspace when `bun.lock` changed. If unavailable, architecture routes return 503, everything else works.
- Serves the repo map's explorer (`repo-map-explorer.service`, `127.0.0.1:4350`, another address through `REPO_MAP_EXPLORER_URL`) as the data of the app's repo map; only its Map view needs it.

Units use `%h` and `GIGACHAD_ENV_FILE`, not `EnvironmentFile` (systemd must not parse credentials).

`gigachad-bot-genai-host.service`:

- Runner: `deploy/run-production-genai-host.sh` → `run-genai-host.sh`, `GENAI_HOST_PORT=8301` from the unit.
- Development's genai-host (`run.sh`) restarts by itself once a commit in the main checkout changed `genai-host/`, `packages/` or `bun.lock`. For an uncommitted edit, `kill` the process listening on 8300: `run.sh` starts it again.
- Unit `PATH` includes mise shims (`pi`) and linuxbrew (`bun`).
- Loads `~/.secrets` (gateway API-key providers) and `$ENV`; installs `genai-host/`'s locked dependencies when missing or older than its manifest or lockfile.
- Serves the completion gateway, the engine bridge to the Pi engine (with the moved and frozen threads of the threads store, below), the MCP tool server and auth; it runs no Pi session (threads run in the Pi engine's own unit) and no factory action (the backend runs the factory CLI).
- Ordered after `gigachad-bot-pi-engine.service` (`Wants`, `After`), so the Pi engine's service answers before genai-host connects.
- genai-host depends on completion-bridge, harness-bridge and memory-store as `workspace:*` (`packages/`): their changes land and deploy as gigachad's own.
- Runs whatever `pi` is installed (no pin, mise updates Pi): `run-genai-host.sh` installs the Pi SDK of `pi --version` at start, and `GET /health` answers `{ok, piVersion}`.
- Development and production genai-hosts share the token file `~/.local/state/gigachad-bot/genai-host.token` (`GENAI_HOST_TOKEN_FILE` overrides) and `~/.pi/agent` (logins, models), like `$ENV` and `~/.secrets`. `src/lib/host_files/host_access.py` hides that path.

Tool server (MCP server `gigachad` inside genai-host, `genai-host/src/tools/`: the tools role files list as `serverTools`):

- Each genai-host runs its own, loopback only: development `127.0.0.1:8320` (`run-genai-host.sh` default), production `127.0.0.1:8321` (`GIGACHAD_TOOLS_PORT` in the unit).
- Each calls its own backend's `/api/internal/tools/*` with genai-host's token: `GIGACHAD_BACKEND_URL`, development `http://127.0.0.1:8001`, production `http://127.0.0.1:8002` (unit). Unit values win over `$ENV`: never set either there.
- Terminal token: `GIGACHAD_TOOLS_TOKEN` (role `supervisor`, every tool but the zettelkasten's), as `export GIGACHAD_TOOLS_TOKEN=<random>` in `~/.secrets` (e.g. `openssl rand -hex 32`, or a command substitution reading the secret store). Both genai-hosts load it at start; unset or empty means no fixed token. Restart genai-host after a change.
- Terminal Pi needs the same value in its own environment; its `~/.pi/agent/mcp.json` entry and the `tool-server-wake.ts` user extension target development's genai-host (`:8320`): see `pi-extensions/README.md`.
- `terminal` needs `tmux`, `mkfifo`, `bash` and `cat` on genai-host's `PATH` (the unit's for production). Its processes find the variables `packages/harness-bridge/src/handedOnEnvironment.json` lists, as an agent's shell does, without genai-host's own addresses and state folders (`genai-host/src/tools/childEnv.ts`).
- `web_search` reads `$PI_CODING_AGENT_DIR/web-search.json`, else `~/.pi/agent/web-search.json`: `searchRouting` required, `!command` and `$VAR` key sources refused. Providers' API keys must be in genai-host's environment (`~/.secrets` or `$ENV`), else every provider is unavailable.
- `web_fetch` for agents refuses only non-http(s) URLs: no SSRF guard (genai-host's own routes still need their tokens). A chat's reaches public addresses only (`genai-host/src/tools/publicFetch.ts`), since chats are open to logins without host access.
- Each keeps its own tool state in `GIGACHAD_TOOLS_STATE_DIR` (`tool-server.json`: bound thread tokens; `intercom-messages.sqlite`: messages between sessions; `intercom-callers.json`: terminal sessions that called the intercom; `terminal/`: runs, tmux socket): development `~/.local/state/gigachad-bot/` (unset), production `~/.local/state/gigachad-bot/prod-tools/` (unit). A shared one would make each instance overwrite the other's tokens, and only one genai-host can hold the message store open: a second one on the same directory ends at start with an error, as does one whose store cannot be read.

Secret allow list (names agents may use through `terminal` `start` `secrets` and `list_secrets`):

- File `~/.config/gigachad/secrets.env` (`GIGACHAD_SECRETS_FILE` overrides), owner-maintained, outside every repository; a missing file adds no names; re-read on every use.
- Names saved under Settings, "Passkeys and secrets" (table `vault_access`), count as well and are the same on every host. This host's file wins for a name in both, and a refused file blocks both.
- Mode `600`: a file readable or writable by group or others is refused whole, like one with a malformed line.
- Lines `NAME=<value>`, `NAME` matching `^[A-Z_][A-Z0-9_]*$`; blank lines and `#` comments skipped. A value starting `bw://` or `op://` is resolved by the backend's CLI at use ("Provision thread secret requests"), anything else is literal.
- Role restriction: a sidecar `roles/<role>.secrets` lists the names that role may use, one per line; no sidecar means every allow-listed name. Terminal Pi (role `supervisor`) is never restricted.
- Masking: `terminal` replaces every injected value in its logs, results, wake lines, exit reports and notices. It guards against accidental leakage only, not an agent that encodes a value on purpose or reads the allow-list file with its own shell.

Other machines, for switching hosts and for agents' jobs: [gigachad-network.md](gigachad-network.md).

`gigachad-bot-pi-engine.service` (the Pi engine, the only engine of development and production: harness-bridge's Pi service, holding the Pi processes of every thread genai-host's engine bridge drives):

- How it starts: only as harness-bridge documents it (its README, "Pi engine"): `connectPi()` starts the service detached when none serves the state dir, with the caller's environment, and replaces an older idle one. The service lives in the cgroup of whoever called it, so the unit calls it first: `run-pi-engine.sh` installs the workspace when stale, exports the gateway variables (its Pi processes reach production genai-host's gateway) and runs genai-host's keeper `genai-host/src/engine/piService.ts`.
- The keeper calls `connectPi()` on its defaults (agent dir `PI_CODING_AGENT_DIR`, may come from `$ENV`, else `~/.pi/agent`; state dir `<agent dir>/harness-bridge`), the same genai-host uses, then again every 15 s. It never exits on a failed connect (it logs and retries).
- `Type=notify`: the unit is active once the keeper has reached a service; genai-host's unit starts after it (`Wants`, `After`), so genai-host connects to the unit's service instead of starting one.
- `KillMode=process`: stopping or restarting the unit ends only the keeper; the service, its Pi processes and their turns keep running, and the next keeper connects to them. Each Pi process and the children of its tools lie in a `harness-bridge-pi-*.scope` of its own beside the unit, not inside it. Ending the service itself ends every running turn (with an error): `systemctl --user kill gigachad-bot-pi-engine.service`, only by hand, when idle. A process a tool detached outlives it in its scope; `systemctl --user list-units 'harness-bridge-pi-*.scope'` lists the leftovers.
- One service for development and production (they share `~/.pi/agent`): `run.sh` always starts it, the unit when installed (never stops it; a unit that does not start ends the run), else the script itself.
- Who owns the service (the cgroup it lives in):
  - genai-host restart or redeploy: the unit's service keeps running and stays the unit's.
  - Service crash: the keeper starts a new one within 15 s. genai-host starts one itself when it needs the service first; that one lives in genai-host's cgroup and is ended by genai-host's next restart, until the next deploy (below) or a crash hands it back.
  - harness-bridge update: the deferred genai-host job restarts the keeper right before genai-host (`ran pi engine: keeper restarted`). The new keeper replaces the older service once it is idle, from the unit, before genai-host can. A service running a turn refuses and stays: the keeper retries every 15 s, but genai-host, restarted meanwhile, may replace it first once idle (when the new harness-bridge serves a method the old one lacks); that one is genai-host's again.
- Needs `rg` (package `ripgrep`) on the unit's `PATH`: the engine's thread search runs it, and fails with an error without it. Full and landed master runs report `failed pi engine` on a host without it and deploy the rest.
- Needs `bwrap` (package `bubblewrap`, Arch: `sudo pacman -S bubblewrap`) on the unit's `PATH`, and a kernel that allows unprivileged user namespaces. A thread that runs during or after its merge gets the main checkout as a read-only mount through it ([Architecture](architecture.md), Reading sessions).
  - Check as the service user: `bwrap --bind / / --ro-bind "$REPO" "$REPO" true` exits 0.
  - Without it those turns fail with a message naming bubblewrap; turns in a worktree run as before.
- Never restarts the service on a deploy or landing: full and landed master runs start the unit only when it is not active (`ran` / `skipped pi engine`); the genai-host job restarts only the keeper.
- A unit that is not installed or does not come up: `failed pi engine` (a deploy failure).
- Logs: the keeper to the journal; the service to `service.log` in the state dir.

Threads store (old threads the Pi engine serves under their old ids; contract and module `genai-host/src/engine/threadsStore.ts`):

- One store for every genai-host of the host: `~/.local/state/gigachad-bot/threads` (`moved-threads.json`, `frozen-threads/`). genai-host only reads it, except that renaming a moved thread blanks its stored title.
- Moved thread: an old thread a Pi session continues. It keeps its old id as an alias of the Pi session id and is served by Pi like a native Pi thread (history, title, marks, sending, steering, models).
- Frozen thread: an old thread of a harness Pi does not serve (e.g. `claude-bare`) or without a Pi session. Listed, searchable by title, transcript readable without its images; every change is refused as read-only.
- Thread ids stay: links, owners, thread settings and tool grants keep working.
- genai-host reads the store at start and after its engine bridge reconnects.
- No `frozen-threads/` folder: the machine has no frozen threads.
- `frozen-threads/` without its index, or a broken file in it: genai-host starts, Pi threads work, frozen threads answer `unavailable`. A broken `moved-threads.json` makes every engine call answer `unavailable`.
- Thread setup versions live in genai-host's `thread-config-versions.pi.json`: every moved thread gets its setup at its first turn on Pi.

A moved supervisor thread gets no factory notices:

- Cause: its factory grant was bound under its old id; it gets a new grant, bound to its Pi session, at its first turn on Pi.
- Fix: send the thread one message; the turn's setup refresh binds the new grant and notices arrive from then on.
- Check: `~/.pi/agent/factory/supervisors/<thread id>.json` and genai-host's `factory-grants.json` (in the tool state dir) name the thread's Pi session as `engineSession`.

`redeploy.sh` and genai-host:

- Full deploy (`redeploy.sh`, no arguments, also started by `POST /api/deploy/redeploy`): every area; each run writes a report (below). Usage error exits 2, a failed step 1.
  - Leaves the factory release: a factory change in its range stays owed, and the next landing or catch-up promotes it.
- Backend and preview gate each get 300 s to come up after their restart (`run-backend.sh` may need `bun install` plus 30 s per helper service). One that does not is a failed step: the areas after it are still deployed, and the run exits 1 at its end. The failed area stays owed (below), so the next run restarts it again.
- genai-host restart for a genai-host change is deferred: the backend restarts first and never waits for genai-host.
  - Requested when `genai-host/` changed, the installed `pi --version` differs from `/health`'s, or genai-host is down.
  - Request = `systemd-run --user --unit=gigachad-bot-genai-host-restart bash redeploy.sh restart-genai-host <report file>`; one job at a time (an active unit reports `deferred genai-host: already pending`).
  - The job first restarts the Pi engine unit's keeper (no turn ends, see above), then restarts genai-host at once (it holds no agent runs: threads run in the Pi engine's unit, factory runners are the backend's) and waits up to 5 min for it to answer.
  - One pending job satisfies later requests. Without `pi` on `PATH` it fails at once.
- A factory update restarts nothing: the backend runs the factory CLI once per call, so every call uses the release current at its start.
- `redeploy.sh landed <gigachad|pi-context-prune> <repo dir> <branch> <commit>`: makes a landing live, called by the `after_land` hook in that repository's `factory.yaml`. For `pi-context-prune` it only runs `pi update` of the package, which applies on `/reload`; the points below are gigachad's.
  - Refuses (exit 1) unless `<commit>` is an ancestor of `<branch>` in `<repo dir>`; pushes only `<commit>:refs/heads/<branch>` to `origin`.
  - Production follows `master`: another branch is pushed and the deploy skipped.
  - Range = what production runs (prod HEAD) .. `origin/master` after a fetch, so earlier pushed commits go out too.
  - Areas of the range (`deploy_areas` in `deploy/lib.sh`): nothing, push alone (`.docs/`, `tests/`, `src/lib/*/tests/`, `conftest.py`, `factory/`, `factory.yaml`, top-level `*.md`) · frontend (`src/frontend/`: builds the UI, a failed build keeps the former one; the last five builds stay for pages still open on them) · genai-host (`genai-host/`, and the agents' contracts `agents/*.ts`, `agents/package.json`, which it loads) · heavy-jobs (`src/heavy_jobs/`: installs its environment, restarts nothing) · backend (everything else: restarts the backend with its C4 service, and the preview gate) · factory (every folder the factory runs on, also shared packages, which `release.ts dirs` of the factory names: promotes the release, below). A deploy that cannot get these folders from the main checkout fails before it changes production.
  - Any of backend/genai-host/frontend/heavy-jobs first updates the production clone (rebase, main checkout's packages on changed lockfiles).
- The network: every host deploys itself, nothing is copied between hosts.
  - A run that moved production tells the other hosts (`POST /api/deploy/catch-up`, Tailscale identity), each then runs `redeploy.sh catch-up`. A host that was off catches up by `gigachad-bot-catch-up.timer`.
  - A catch-up merges `origin/master` into the main checkout's `master`, deploys the range and tells nobody. With nothing new and nothing owed it writes no report. Local commits origin lacks are kept: `master` moves to the merge of both once the quick gates passed on it, else the catch-up fails and `master` stays.
  - An area a run did not finish stays in `~/.local/state/gigachad-bot/deploy-owed`: every later run deploys it again, a catch-up also when nothing new landed.
  - Catch-ups that fail on the same commit wait longer each time (15, 45, 105 minutes) and end after five, until a new commit or a full `redeploy.sh`. The count is in `catch-up-tries` beside it.
  - The owner's selections (settings, model catalog and defaults, system prompts) are exchanged between the hosts by `src/lib/machine_sync/settings_sync.py`: the newest change wins. Pi's logins for Anthropic, Mistral and OpenRouter are shared too ([gigachad-network.md](gigachad-network.md)). Everything else stays on its host, other keys and logins too: a synced model answers only where its login exists.
  - Landings are first come, first served: the later one merges the earlier one in, runs its gates on both together and pushes. A conflict or a failing gate refuses the push and needs a person.
  - The caller's login needs [host access](gigachad-network.md#host-access) on every host.
- Apart from the heavy jobs' environment a deploy installs no dependencies: it takes the main checkout's (`~/git/gigachad-bot`), as `agent-worktree` does: `agent-subvol clone` of `src/frontend/node_modules`, `agent-venv` overlay for `.venv`. Only when a lockfile changed or the folder is missing. The bun workspace's packages are installed by the starts of the backend and genai-host, which a changed `bun.lock` both restarts. A commit whose `uv.lock` or frontend lockfile differs from the main checkout's stops the deploy (`failed main checkout`) before the switch; the main checkout's `after_merge` hook installs. The UI build waits up to 5 minutes for a running install there (`.git/packages.lock`), so take that lock for an install by hand: `flock .git/packages.lock npm ...`. Override: `GIGACHAD_MAIN_DIR`. The factory release installs its own dependencies. genai-host still installs on start.
  - The `agent-venv` overlay holds no console scripts: the main venv's are added to it, shebang pointed at the overlay's python.
  - After the switch production checks `.venv/bin/uvicorn --version`; when one fails it installs its own (`uv sync --frozen`) and reports it, and fails the run before any restart when that fails too.
- `XDG_STATE_HOME`, `PI_CODING_AGENT_DIR` and `MEMORY_STORE_ROOT` of the caller act on the deploy when set, also on its deferred job. An agent session's private agent folder (`<agent dir>/harness-bridge/launch/<id>/agent`) counts as the user's `<agent dir>`.
- Every mode takes `~/.local/state/gigachad-bot/deploy.lock` (waits), except `restart-genai-host`.
- Report: `~/.local/state/gigachad-bot/deploys/<UTC time>-<full|landed|catch-up>-<6 random characters>.log`, path printed first. Header `deploy <full|landed|catch-up> [gigachad <branch>] <old>..<new> <time>`, then `<ran|skipped|deferred|failed> <step>: <detail>` per step (push, production clone, deps, systemd units, backend, preview gate, genai-host, frontend, heavy jobs, pi engine). The deferred job appends its lines.
- The factory runs as a promoted release, not from a checkout. The running factory is `~/.pi/agent/factory/releases/current`, moved by `bun run promote` in `packages/agent-factory` (`rollback`, `release-status` beside it; `src/release.ts`). A landing that changes a folder the factory runs on (the areas above) promotes it.
  - `~/.local/bin/factory` and `factory-mcp` point into `current`, and the backend runs the factory CLI per call (above), so a promotion reaches the next call without a restart.
  - One-time scripts are the promotion's: gigachad's own deploy runs none.
- Failure tail: every run with a report ends its stdout with its `failed` lines and `report: <path>`, so they are in the last 10 lines the after_land hook's notice shows. An unexpected command error is recorded as `failed deploy: <command> exited <code>`.
- Pending failures: the deferred job, a full deploy and a catch-up run outside the hook, so their failures go to `~/.local/state/gigachad-bot/deploy-failures.pending`; the next landed run reports each as `failed earlier deploy`, removes the file and exits 1. Until a plan lands they stay unseen.

| Service | Development | Production |
| --- | --- | --- |
| FastAPI | `127.0.0.1:8001` | `127.0.0.1:8002` |
| LikeC4 | `127.0.0.1:8011` | `127.0.0.1:8012` |
| PostgreSQL | `gigachad-dev` container/volume | `gigachad-prod` container/volume |
| genai-host (completion gateway, usage, engine bridge) | `127.0.0.1:8300` (`run.sh`) | `127.0.0.1:8301`, same token file and `~/.pi/agent` |
| genai-host's tool server (MCP) | `127.0.0.1:8320` | `127.0.0.1:8321` |
| Pi engine | Socket in `~/.pi/agent/harness-bridge`, one service for both (the unit when installed) | Same |
| Factory preview gate | `127.0.0.1:30185` | Same default, one instance per machine, behind Serve `:8445` |

On failure, read the logs; do not expose another listener:

```bash
journalctl --user -u gigachad-bot.service -n 100 --no-pager
journalctl --user -u gigachad-bot-genai-host.service -n 100 --no-pager
journalctl --user -u gigachad-bot-pi-engine.service -n 100 --no-pager
```

### Provision the code sandbox

The scripts of interactive plots run in [Agents-in-a-box](https://github.com/patrickab/Agents-in-a-box) (rootless Docker, gVisor).

```bash
git clone https://github.com/patrickab/Agents-in-a-box.git "$HOME/git/Agents-in-a-box"
cd "$HOME/git/Agents-in-a-box"
./scripts/setup_agent_sandbox.sh
cd "$PROD" && uv run agent-sandbox doctor --profile gigachad
```

- Setup installs Docker/runsc, builds the image, configures host services. Existing installations need only `./scripts/setup_host_services.sh`.
- Ollama stays on loopback (setup refuses to bridge a port bound to `0.0.0.0`); a persistent alias/socket proxy exposes it to sandbox containers at `10.200.200.1:11434`.
- The bundled `gigachad` profile mounts `${HOME}`-relative absolute paths for the real OMP binary, Python interpreters and `~/.omp`. Its OMP path assumes mise's `github-can1357-oh-my-pi` install directory: if `mise` names it differently, override that mount in a custom profile.
- **Do not** mount a mise shim or edit installed profiles (`uv sync` replaces them). Put custom profiles in the directory named by `AGENT_SANDBOX_PROFILE_PATH` (searched before bundled ones).
- Doctor must pass.

### Retire omp-web (once per host)

On a host still running omp-web, after the redeploy that removed it:

1. Turn off Tailscale Serve on `:8443` (pointed at the removed gate):

   ```bash
   tailscale serve --https=8443 off
   tailscale serve status   # expect :443, :8444 and :8445 only
   ```

2. Remove the `GIGACHAD_OMP_WEB_*` lines from `$ENV`.
3. Once its omp sessions are idle (stopping the host daemon ends them), remove the three units:

   ```bash
   cd ~/.config/systemd/user
   units=(gigachad-bot-omp-web-gate.service gigachad-bot-omp-web.service gigachad-bot-omp-web-host.service)
   systemctl --user disable --now "${units[@]}"
   rm "${units[@]}"
   systemctl --user daemon-reload
   ```

4. Optional cleanup: `~/.local/share/gigachad-bot/ompweb-upstream*` (served worktree, daemon log, lock) and `~/git/ompweb_original`. Old omp sessions stay in `~/.omp/agent/sessions`, reachable through the `omp` CLI.

Development: `run.sh` no longer starts omp-web. An instance an earlier `run.sh` started on `127.0.0.1:30177` ends with that run; its `ompweb host` daemon loop (started with `setsid`) runs until you stop it, once its omp sessions are idle: `pkill -f 'omp-web.js host'`.

### Remove learn mode (LearnHarness)

Once per machine that ran it, after deploying a revision without it (`redeploy.sh` and the unit installer leave old units alone):

```bash
systemctl --user disable --now gigachad-bot-learnharness.service gigachad-bot-learnharness-gate.service gigachad-bot-learnharness-backup.timer
rm ~/.config/systemd/user/gigachad-bot-learnharness*
systemctl --user daemon-reload
tailscale serve --https=8444 off
sed -i '/^GIGACHAD_LEARNHARNESS_/d' ~/.config/gigachad-bot/env
rm -rf ~/git/learnharness ~/.local/share/gigachad-bot/learnharness* ~/.local/share/gigachad-bot/backups/learnharness
```

### Provision the agent factory

- Tasks run in the service user's Pi agent-factory package: each in a detached runner (`bun runner.ts`, in its own `systemd-run --user --scope`, so a backend restart leaves it running), files under `~/.pi/agent/factory/`. The backend runs the package's CLI.
- The only factory unit is the preview gate.

Required on every host that runs factory tasks, current for the service user:

| Dependency | Source | Installed as | Without it |
| --- | --- | --- | --- |
| `agent-factory` (core, `factory` CLI, Pi extension) | `packages/agent-factory` of this repo | The promoted release (`~/.pi/agent/factory/releases/current`, `bun run promote` in the package; a gigachad landing that changes a folder the factory runs on promotes it), with `~/.local/bin/factory` and `factory-mcp` linked into it; Pi loads the extension from the same path | No task starts; the board reports `factory_plugin_missing` with this link |
| `agent-worktree` | [`.os`: `chezmoi/dot_local/bin/executable_agent-worktree`](https://github.com/patrickab/.os/blob/master/chezmoi/dot_local/bin/executable_agent-worktree) | `~/.local/bin/agent-worktree` (`chezmoi apply`, or copy the script to a directory on the service's `PATH`) | No worktree task starts (tasks in the checkout still do) |

Factory CLI:

- The backend finds `factory` on its unit's `PATH` (set in `gigachad-bot.service`, not the login shell's), which includes `~/.local/bin`, where the release's command is linked (agent-factory's install steps).
- `AGENT_FACTORY_CLI` in `~/.config/gigachad-bot/env` is optional (loaded by `run-backend.sh` through `deploy/load-env.sh`; a variable the unit already sets wins). Leave it unset: a path outside the current release makes the backend run an older factory than everything else.
- The binary's `#!/usr/bin/env bun` finds `bun` on the unit's `PATH` through mise's shims or linuxbrew.
- The backend runs the CLI per call: a release switch reaches the next call, no restart. Not runnable (not on `PATH`/`AGENT_FACTORY_CLI`, not executable) is `factory_plugin_missing`.
- Runners started from an old clone or the old plugin location (`~/.pi/agent/extensions/factory/`) keep running.

| Concern | Contract |
| --- | --- |
| Previews | `gigachad-bot-preview-gate.service` runs `run-preview-gate.sh --prod` on loopback `:30185`. Serve `:8445` points at it. The backend derives that address from the [machine file](#2-describe-the-machine), the loopback address without a `tailnet`; `GIGACHAD_PREVIEW_URL` overrides it. Preview processes stay on loopback ports 8100–8299 |
| Preview database | Each preview gets a throwaway database on the development server, never production's: `run-backend.sh --prod` sets `GIGACHAD_PREVIEW_DATABASE_URL` to it from `POSTGRES_PASSWORD_DEV`. Without that password, or with the development PostgreSQL down, a preview with a database fails to connect. The role needs `CREATEDB`. The role `scripts/setup-postgres.sh` creates (the image's `POSTGRES_USER`) is a superuser and has it. A live preview can copy the development database instead, which takes disk on this host ([Agent factory](agent-factory.md), Live preview). First production deploy of this: stop running previews before it, as afterwards previews are dropped on the development server and the `gigachad_preview_*` databases of still running ones would stay on production's server |
| Worktrees | `agent-worktree` must be on the backend's `PATH` |

Once per production host, before service startup:

1. Install units, start the gate, publish it:

   ```bash
   "$PROD/deploy/install-systemd-service.sh"
   systemctl --user start gigachad-bot-preview-gate.service
   "$PROD/deploy/tailscale-serve.sh" 30185 8445
   ```

2. Check: `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:30185/` prints `403` (no Tailnet login).

- Repository contracts: [Agent factory](system-overview.md#agent-factory).

## 2. Publish the private HTTPS ingress

1. Inspect existing Serve configuration; this app must own the host's Serve root. Publish with the helper (preserves `/api` and `/healthz`):

   ```bash
   tailscale serve status
   "$PROD/deploy/tailscale-serve.sh" 8002
   tailscale serve status
   ```

   Expected result: `tailscale serve --bg --https=443 --accept-app-caps=gigachad.local/cap/host http://127.0.0.1:8002`.

2. Verify from another permitted Tailnet device. **Never add a public fallback.**

   ```bash
   curl --fail --show-error https://<tailnet-hostname>/healthz
   curl --fail --show-error https://<tailnet-hostname>/api/config
   ```

- Serve publishes the backend, which also serves the host's UI.
- The other routes, development's among them: [Publish the Tailscale Serve routes](#6-publish-the-tailscale-serve-routes). Serve accepts any HTTPS port; only Funnel is limited to 443, 8443 and 10000.

- Then grant your login [host access](gigachad-network.md#host-access).

## 3. Configure the Vercel frontend

| Setting | Value |
| --- | --- |
| Framework | Next.js |
| Root Directory | `src/frontend`, with files outside it included in the build: `next.config.mjs` reads `deploy/addresses.json` |
| Install / build | `npm ci` / `npm run build` (static export, `output: "export"` in `next.config.mjs`) |
| Output Directory | Vercel default: the Next.js preset detects the export and serves `out/` |
| Production/Preview environment | `NEXT_PUBLIC_API_BASE=https://<tailnet-hostname>/api` |

- The build writes `out/`: the three pages (`/`, `/present`, `/share` as `index.html`, `present.html`, `share.html`) and every file they load. No functions, rewrites or `next start`: any server-side Next feature fails the build.
- Redeploy after changing the API base (baked into the bundle).
- Only `next dev` reads the machine file: its `tailnet` is allowed to load dev assets. A build needs neither the file nor bun.
- Tailnet access goes to browsers, not Vercel: browsers make the API requests.
- Keep exact production/local origins in `$ENV`'s `GIGACHAD_CORS_ORIGINS`.
- Restart after backend configuration changes:

```bash
systemctl --user restart gigachad-bot.service
# After a change of GIGACHAD_CORS_ORIGINS also
systemctl --user restart gigachad-bot-preview-gate.service
```

### Preview deployments and CORS

1. Append the exact preview origin and restart the backend.
2. Test from an enrolled browser.
3. Remove the origin and restart when finished.

- **No wildcard shortcuts**, including `*`, in production.
- Keep Tailnet ACLs: CORS complements identity, never replaces it.

## 4. Deployment sequence

1. Update the production worktree and install locked dependencies.
2. Confirm `$ENV` and `~/.secrets` ([what goes where](#4-provide-secrets-and-configuration)). `GIGACHAD_BASE_DIR` unset; `MINERU_SERVER_URL` unset when using local OCR.
3. Provision sandbox/genai-host/factory services; pass sandbox doctor.
4. Start or restart the backend; verify loopback health.
5. Publish private Serve ingress; verify from another permitted device.
6. Deploy the frontend with the matching API base and authorized origin.
7. Run the verification below before use.

- Back up PostgreSQL and the shared Documents/PDF mirror before state-affecting updates.
- Avoid destructive backup synchronization.
- Code worktrees are not application-data backups.

## 5. Verify the deployed path

From a permitted Tailnet device:

1. Check HTTPS `/healthz` and `/api/config`.
2. Check CORS for the exact authorized browser origin:

   ```bash
   curl --silent --show-error --dump-header - --output /dev/null \
     --request OPTIONS https://<tailnet-hostname>/api/config \
     --header 'Origin: <vercel-production-origin>' \
     --header 'Access-Control-Request-Method: GET' \
     --header 'Access-Control-Request-Headers: content-type'
   ```

   Require `access-control-allow-origin: <vercel-production-origin>`. Local `:2999` origins are intentional; preview origins only while authorized.
3. Send a disposable chat; verify `/api/chat` SSE streams and completes (health checks do not prove streaming).
4. Refresh and reopen that chat (persistence), then delete it.
5. Confirm `sudo ss -ltnp '( sport = :8002 or sport = :8301 or sport = :8321 )'` shows loopback only and `tailscale serve status` shows private ingress. **Never test with Funnel.**
6. Check genai-host with its token (no `Origin` header: it refuses one); it answers the installed Pi version:

   ```bash
   curl --fail --show-error -H "Authorization: Bearer $(cat ~/.local/state/gigachad-bot/genai-host.token)" \
     http://127.0.0.1:8301/health
   ```

   Then open a Pi tab, start a disposable thread, send one prompt, delete it.

## 6. Roll back safely

Keep the private hostname and loopback port stable.

1. `systemctl --user stop gigachad-bot.service`. If the rollback crosses a `genai-host/` change, also stop `gigachad-bot-genai-host.service` (it holds no agent runs: threads run in the Pi engine's unit).
2. Restore a known-good code revision in `$PROD` and its matching locked dependencies.
   - Restore configuration only if changed.
   - Restore database or mirror backups only when reverting data is necessary. **Do not overwrite newer user data merely to roll back code.**
   - Applied `db/schema/` steps stay applied: older code ignores what they added; chat metadata it leaves stale is rederived from the chat body once newer code runs again.
   - A revision from before the base `0057_schema.sql` starts only on a database that applied the steps the base replaced, as production's did. On one created from the base it runs its own steps again and fails at startup, changing nothing.
3. Start the services and repeat loopback/Tailnet health checks:

   ```bash
   systemctl --user start gigachad-bot-genai-host.service gigachad-bot.service
   curl --fail --show-error http://127.0.0.1:8002/healthz
   ```

4. Restore the matching frontend deployment, keeping its private API base and exact CORS origin. Restart the backend if its origin configuration changes.
5. To withdraw ingress immediately: `tailscale serve off`. Restore it with the section 2 helper, **never by exposing the backend directly**.
6. genai-host refuses a `pi` other than its revision's pin (`genai-host/package.json`): install that version (mise) before starting it. Its dependencies reinstall on start from the restored lockfile. A revision from before genai-host runs the OMP model source instead: reinstall that revision's units with its `deploy/install-systemd-service.sh` and disable `gigachad-bot-genai-host.service`.
7. A revision from before the omp-web removal serves omp tabs through omp-web: reinstall that revision's units with its `deploy/install-systemd-service.sh`, start `gigachad-bot-omp-web.service`, `gigachad-bot-omp-web-host.service` and `gigachad-bot-omp-web-gate.service`, and restore Serve with its `deploy/tailscale-serve.sh 30179 8443`.

Schema and sync after a code rollback:

- Code from before the column `usage_daily.host` cannot read the table with it, so its usage dashboard answers 500 until rolled forward. Everything else works.
- The sync stream tolerates frontend and backend from different revisions either way; an older backend replays from `since=0`.

Repeat health, CORS, SSE and persistence verification before resuming use.
