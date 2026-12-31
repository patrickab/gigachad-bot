# The gigachad network

The user's own machines, joined by Tailscale. Each host runs a complete gigachad of its own; the network lets you switch between them and lets agents run jobs on all of them.

Setting up a new host from scratch: [deployment.md, "Bring up a new machine"](deployment.md#bring-up-a-new-machine).

## What it does

| You want to | How | Needs |
| --- | --- | --- |
| Work on another host from the browser or phone | Host picker: in the desktop composer, on the phone's New screen | gigachad running there, [host access](#host-access) |
| Let agents use another machine's CPU or GPU | Tools `request_gpu_runner`, `request_cpu_runner`, `request_ci_runner` | [SSH to it](#machines-for-jobs), its tasks allowed in the settings |
| Keep every host on the same version | A deploy tells the other hosts, each then deploys itself ([deployment.md](deployment.md)) | Host access on every host |

## How it works

```text
 browser / phone
      |  HTTPS over Tailscale: login and host access checked by each host
      v
  host A  <- catch-up, selections: HTTPS ->  host B      each: own sessions, files, factory
      |                                         |
      +------------- SSH, jobs only ------------+--->  workhorse (no gigachad on it)
```

- **Host**: runs gigachad. May take tests (`ci`) beside `cpu` and `gpu` jobs.
- **Workhorse**: compute only, reached over SSH. Nothing is installed on it and no root is needed.
- The owner's selections (settings, model catalog and defaults, system prompts) are exchanged between the hosts by `src/lib/machine_sync/settings_sync.py`: the newest change wins.
- The usage dashboard counts every host: each copies the others' usage records every few minutes (`src/lib/machine_sync/usage_sync.py`). A request that sits on several hosts counts once, a host that is off counts with what it sent last. Per host, a shared request counts for the host whose dashboard is open, so the split differs between hosts while the total does not. The development app reads the other hosts too, previews never do.
- Pi's logins for Anthropic, Mistral and OpenRouter are the same on every host (`src/lib/machine_sync/login_sync.py`): the newest wins, a logout counts too. One host renews them for all, because a renewal may replace the token the others hold. They never reach a workhorse.
- Several Claude subscriptions: the owner adds and switches them in the menu behind the account name beside `anthropic` in the sidebar's usage section (`src/lib/machine_sync/claude_accounts.py`). Adding one runs over the shared sign-in as the login `claude:account`. Pi uses one at a time, the same on every host and at once in running threads. The others rest in `auth.json` as `anthropic@<name>`. A new one whose account Anthropic does not tell at once rests as `Unnamed sign-in …` until it does. Production chooses among those with room by itself, on the one host whose turn it is to renew logins: first the accounts with a 5 h window, then those with a weekly limit alone, and API credits last. It goes back to a 5 h account once its window reset, and leaves an account you picked alone for 15 minutes; a limit of a single model does not count. Waiting factory agents go on within minutes. Pi's own `/login` replaces the active one instead of adding. Chat completions bill the same login.
- API credits as the last resort: each Claude account can hold an API key (`API key` in the account's row of that menu, `src/lib/machine_sync/claude_api_keys.py`). A call refused for its limit goes on, on another account with room, else on a key with credit left, for two minutes at a time before the subscription is tried again. While Anthropic does not tell the quota, the refusal alone moves Pi to the next account that may have room, and no key is lent on that guess. Without credit it fails. Only the host that may switch accounts knows whether all are used up: the others ask it when a call is refused, and hear it with the exchange of the keys. A key travels only in the answer to a host that asks and lacks it. A key Anthropic refuses (no credit, a spend limit set in the Console, or an invalid key) rests until the credit renews or the next calendar month begins
  - The keys lie in each host's database, unlike the logins, and travel between the hosts: the newest change wins. Whoever reads the database or its backups can read them, and so can an agent, which gets a key while it needs one
  - Removing an account leaves its key, which goes on paying until it is removed itself
  - Anthropic tells nobody the balance: the credits' bar is an estimate from the calls gigachad made on the key. Only used-up credits that Anthropic refused are certain
  - Mistral calls move from the Vibe plan to the API budget the same way, with the one key Pi has
- What agents may use of Bitwarden and 1Password is the same on every host (`src/lib/machine_sync/vault_access.py`): the names, sites and references of secrets and passkeys and whether agents ask first, never a secret. Each host fetches the secrets itself, so `bw` or `op` has to be logged in there ([deployment.md](deployment.md#4-provide-secrets-and-configuration)).
- Everything else stays on the machine it was made on: sessions, files, the list of machines, other keys and logins (`~/.secrets`, Claude Code, Codex). A synced model answers only where its login exists. Switching the host opens the other machine's gigachad, it does not move a session.
- HTTPS and SSH are separate permissions: a host you can open may still refuse jobs, and the other way round.

### Finding machines

- The other Linux machines signed in to the same Tailscale account appear by themselves (`tailscale status`), without a task. None is contacted over SSH before it is allowed one.
- A workhorse outside the tailnet is added by its SSH address in the settings.

### Switching the host

- A host can be picked while `https://<its tailnet address>/healthz` answers and the same address serves the UI. That is port 443, so always its production, never a development instance.
- The draft's text and the project's name go along in the address's fragment, which no server sees. The text opens in the checkout of the same name, a chat from the phone in the project of the same name. Attached images stay behind.

## Configuration

| What | Where | Applies to |
| --- | --- | --- |
| Who may use a host | Tailscale admin console, Access controls: [host access](#host-access) | The whole tailnet |
| Passing that permission on to gigachad | `tailscale serve ... --accept-app-caps`, on each host: [deployment.md](deployment.md#2-publish-the-private-https-ingress) | One host |
| Machines, their tasks and preference | Settings, "gigachad network" | The host you set it on |
| SSH keys, aliases, jump hosts | `~/.ssh/config` of the user gigachad runs as | One host |

### Host access

| Identity | Authority |
| --- | --- |
| Host-capable login | Host-user execution through OMP, Neovim, factory, and files outside mounts, excluding credential stores |
| Login in `GIGACHAD_ALLOWED_LOGINS` of that host ([deployment.md](deployment.md#4-provide-secrets-and-configuration)) | Chat and own data, own mounted roots only |
| Any other login | Refused, no account |
| Trusted ingress | Tailscale v1.92+ accepts `gigachad.local/cap/host` and forwards `Tailscale-App-Capabilities`, stripping client-supplied copies |
| Backend / gate | Trust only private ingress to loopback (`src/backend/identity.py`) |

1. Grant it in the tailnet policy, not in `$ENV`: <https://login.tailscale.com/admin/acls/file>. Every host needs an entry in `hosts` and in `dst`. Keep the existing rules:

   ```jsonc
   "hosts": {
     "<host A>": "<its tailnet IP>",
     "<host B>": "<its tailnet IP>"
   },
   "grants": [
     // ...existing grants...
     {
       "src": ["<your Tailscale login>"],
       "dst": ["<host A>", "<host B>"],
       "app": { "gigachad.local/cap/host": [{}] }
     }
   ]
   ```

2. Open `https://<tailnet-hostname>/api/config` of each host: `host_access` is `true` for granted logins, `false` otherwise.

- A missing grant or a Serve route without `--accept-app-caps` fails closed: the page opens, agent sessions answer 403.

### Machines for jobs

- List: `~/.config/gigachad/machines.json` (`GIGACHAD_MACHINES_FILE` overrides), shared by development and production of one host; each host has its own.
- Preference weighs the free machines against each other. One set to "Only when named" takes a job only when the agent names it.
- A machine needs Linux, `tmux` (3.2 or newer) or `screen`, and `flock`, for GPU jobs `nvidia-smi`. The same holds for the machine gigachad runs on.
- SSH runs as the service user without a prompt: `ssh -o BatchMode=yes <address> true` must succeed from the backend's environment. A key with a passphrase needs an agent the service reaches (`SSH_AUTH_SOCK`), an unknown host key one login by hand first.
- Reservations are sessions named `gigachad-*` on the machine, in a `tmux` server of gigachad's own: `tmux -L gigachad ls` lists them, `tmux -L gigachad kill-session -t <name>` frees one with its job. A machine without such a `tmux` holds them in `screen`: `screen -ls`, `screen -S <name> -X quit`. One without a job ends by itself after 15 minutes.
- Jobs run through `scripts/machine-job.sh`, which the tools' answers name. A project keeps its data and environment in `~/gigachad-jobs/<project>/shared` on the machine, every job has its own `runs/<session>` beside it.
  - Run folders are never deleted: remove old ones by hand when a disk fills up.
- A machine that ends a user's processes at logout (`KillUserProcesses=yes`) also ends the reservation.

## When something does not work

| Symptom | Check |
| --- | --- |
| A host is missing from the picker | It is Linux, on the tailnet and signed in to the same Tailscale account: `tailscale status` |
| It is listed but cannot be picked | `curl https://<tailnet-hostname>/healthz` from the current host: gigachad or its Serve route on 443 is down |
| It opens, but agent sessions answer 403 | `host_access` in its `/api/config`: first the grant in the policy, then `AcceptAppCaps` in `tailscale serve status --json` on that host |
| Your sessions are not there | Another host, or development instead of production: each has its own |
| Agents get no machine | The tool's answer names the reason per machine; "gigachad network" in the settings shows the same state |

## Code

- `src/lib/machine_sync/machines.py`: finding, probing and reserving machines. `src/backend/routes/machines.py`: its API, host access only.
- `src/lib/machine_sync/settings_sync.py`: the exchange of the owner's selections.
- `src/backend/identity.py`: login and host access.
- `src/frontend/features/settings/MachinesWindow.tsx`: the settings. `src/frontend/lib/hostHandoff.ts`: what goes along to another host.
