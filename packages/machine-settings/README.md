# machine-settings

What differs per machine, in one optional YAML file, and the one implementation that reads it for TypeScript and shell.

## The file

- Path: `$GIGACHAD_MACHINE_FILE` when set, else `${XDG_CONFIG_HOME:-$HOME/.config}/gigachad-bot/machine.yaml`
- Optional, as is every entry: what it leaves out has the value below
- It holds no ports, checkout paths, secrets, user preferences or repository rules
- It is read at every call: a change needs no restart of the reader, but a caller may keep what it read
- A file with an unknown entry or an invalid value is refused whole, with a message that names the file and the entry

```yaml
name: workstation
tailnet: example-1234.ts.net
reserved: 8
```

| Entry | Accepts | Without it | Meaning |
|---|---|---|---|
| `name` | DNS label, lower case | the host name up to its first dot, lower-cased | the machine's name, also its node name in the tailnet |
| `tailnet` | DNS name of at least two labels, without the node | unset: no tailnet address | the tailnet through which the machine is reached |
| `cores` | integer from 1 | the machine's logical cores, whatever CPU quota or affinity the reading process has | cores of the machine |
| `reserved` | integer from 0 | 4 | cores never booked |
| `suiteCores` | integer from 1 | 8 | cores of one test suite |
| `suites` | integer from 1 | 2 | suites at once |
| `agentSlots` | integer from 1 | by memory: 2, from 24 GiB 10, from 48 GiB 40 | agent work folders (pi-slots) on the machine |
| `appStartMb` | integer from 1 | 8000 | memory an app slot may take while it starts |
| `appReserveMb` | integer from 0 | 2000 | memory kept free beside a starting app |
| `appCompressBelowMb` | integer from 0 | 12000 | available memory below which frozen apps are compressed |
| `appStopBelowMb` | integer from 0 | 5000 | available memory below which apps and thread browsers unused for 5 minutes end |
| `warmPreviews` | integer from 0 | 2 | warm live previews per repository |
| `perfDetailDays` | integer from 1 | 90 | days for which single performance records are kept; their daily summaries stay |

- A name of digits alone needs quotes (`name: "42"`), else YAML reads a number
- An entry without a value (`tailnet:`) is invalid: leave its line out

## The command

```bash
scripts/machine-settings.sh               # every entry: name, value, source, tab-separated
scripts/machine-settings.sh --json        # {"cores": {"value": 16, "source": "hardware"}, ...}
scripts/machine-settings.sh get tailnet   # the value alone, an empty line when unset
scripts/machine-settings.sh scarce        # true or false: is the machine scarce of CPU or memory now
```

- Scarce: load above `cores`, or available memory below `appStopBelowMb`; unknown available memory never counts

- Sources: `file`, `hardware` (derived from this machine), `default`, `unset`
- Exit 2 with the reason on stderr and nothing on stdout: a refused file or a wrong argument
- It needs bun on `PATH` and no installed packages

## From TypeScript

```ts
import { isMachineScarce, machineSettings, machineSettingSources } from "machine-settings";

const { name, tailnet } = machineSettings();
const host = tailnet === null ? null : `${name}.${tailnet}`;
```

- All three throw `MachineFileError` for a refused file
- Tests set `GIGACHAD_MACHINE_FILE` to a file of their own or a path that does not exist, never the developer's file
- `src/entries.ts` is the one declaration of entries, defaults and rules: a new entry goes there and into the table above

## The browser scope

- `machine-settings/browser-scope` names the systemd slice of agents' browsers and the options that limit one browser, for genai-host and the factory

## The test run folder

- `src/test-run-folder.ts` is the preload of the repository's `bun test` runs: a temp folder per run, removed with what the run left behind
- It lives here because every factory release holds this package
