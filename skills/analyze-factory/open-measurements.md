# Open measurements: agent factory

Questions about the agent factory that only later records can answer. The form of an entry and the duties of a round: [.docs/evaluation.md](../../.docs/evaluation.md).

**Round of 2026-12-28.** The first six entries ask whether the plan `gigachad-bot/factory-round-2026-12-28` helped, the seventh whether reviewers need more context. Their counts begin with this block, run as [SKILL.md](SKILL.md), "Get the data", says, after a full export. It gives three `sides`:

| Side | Waves | Merged tasks |
|---|---|---|
| `week before` | merged waves begun in the 7 days before 2026-12-27T01:39Z, when `factory-lean` first ran | 1,774 in 242 waves |
| `baseline` | merged waves begun from 2026-12-27T01:39Z to 2026-12-28T07:00Z | 400 in 43 waves |
| `after` | the first 40 merged waves whose every factory release holds the plan | open |

- `LANDED` holds two commits, as master's history was rewritten after the plan landed: releases from before hold its landing as `c21f66e1b5` ("Merge plan factory-round-2026-12-28"), later ones only as `a50efdb803` ("fix(factory): waves no longer block for good or wait needlessly for cores"), and many hold both
- The landing alone starts no wave on the plan's version: only a promoted release does (SKILL.md, "`master` is not what runs"). So the block asks git whether each of a wave's `releases` has one of the two as an ancestor
- Run it in a checkout whose git holds both commits and the releases, else it stops with an error: `c21f66e1b5` is no ancestor of master and stays only through older refs
- The block stops with an error below 40 such waves: too few records, the entries stay open
- The intercom for factory agents (`05bb200df2`) landed on 2026-12-28 about two hours before the plan (`c21f66e1b5`), so every wave of `after` holds both: a change in orchestrator cost or turns may come from either
- Another baseline than the one written here means the records were computed again with another definition: compare with what the block prints then, and name both

```python
from frames import *
import json, subprocess
from pathlib import Path

LANDED = ("c21f66e1b5", "a50efdb803")  # the plan's landing in the old and in the rewritten history
FROM, TO = datetime(2026, 12, 27, 1, 39, tzinfo=UTC), datetime(2026, 12, 28, 7, 0, tzinfo=UTC)
FACTORY = Path.home() / ".pi/agent/factory"
SESSIONS = Path.home() / ".pi/agent/sessions"

def is_ancestor(commit: str, release: str) -> bool:
    code = subprocess.run(["git", "merge-base", "--is-ancestor", commit, release]).returncode
    if code > 1:
        raise ValueError(f"git does not know {commit} or {release}")
    return code == 0

def holds_plan(releases: list[str]) -> bool:
    held = [any([is_ancestor(commit, release) for commit in LANDED]) for release in releases]
    return bool(held) and all(held)

merged_waves = waves.filter(pl.col("stage") == "merged")
sides = {
    "week before": merged_waves.filter(pl.col("beganAt").is_between(FROM - timedelta(days=7), FROM, closed="left")),
    "baseline": merged_waves.filter(pl.col("beganAt").is_between(FROM, TO)),
}
later = merged_waves.filter(pl.col("beganAt") > TO).sort("mergedAt")
is_on_plan = [holds_plan(releases or []) for releases in later["releases"].to_list()]
sides["after"] = later.filter(pl.Series(is_on_plan, dtype=pl.Boolean)).head(40)
if sides["after"].height < 40:
    raise ValueError(f"Too few waves on the plan's version: {sides['after'].height} of 40")
for name, side in sides.items():
    print(name, side.height, "waves", side["mergedTasks"].sum(), "merged tasks", side["beganAt"].min(), side["mergedAt"].max())

def of_side(rows: pl.DataFrame, side: pl.DataFrame) -> pl.DataFrame:
    return rows.filter(pl.col("wave").is_in(side["wave"].implode()))
```

## Did the wait for cores per merged task fall?

- State: open
- Count: the block below, after the round's block: mean `queuedMs` of the merged tasks, their gate queues, core bookings and waits for an agent slot
- Baseline: 12.60 min, 400 merged tasks, 2026-12-27T01:39Z to 2026-12-28T07:00Z; 3.81 min, 1,774 merged tasks, in the 7 days before
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
for name, side in sides.items():
    done = of_side(tasks, side).filter(pl.col("state") == "done")
    print(name, done["queuedMs"].mean() / 60_000, "min, known for", done["queuedMs"].count(), "of", done.height)
```

- The owner's figures are 12.8 and 4.2 min. They sum `booking.gotAt - booking.askedAt` of every `command` fact in `run-facts/machine/` by its time, also of commands of no task or wave (3,183 of 5,116 min in the baseline), and leave out the waits for a slot. The count here holds the tasks' own waits only
- The first recorded core booking is of 2026-12-24T17:35Z: the week before is too low by the command waits until then, and holds the core-wait outage of 2026-12-25
- Load moves it too: tasks of waves begun on 2026-12-27 waited 15.9 min, on 2026-12-28 3.2 min. Name how many waves ran at once beside the result

## Did landing check time outside its steps fall?

- State: open
- Count: the block below, after the round's block: `runMs` of the gate runs of kind `landing` minus the sum of their steps
- Baseline: 3.70 of 9.20 h, 40%, 84 landing runs of 43 waves, 2026-12-27T01:39Z to 2026-12-28T07:00Z
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
for name, side in sides.items():
    landings = of_side(gates, side).filter(pl.col("kind") == "landing")
    steps_ms = landings["steps"].list.eval(pl.element().struct.field("durationMs")).list.sum().sum()
    run_ms = landings["runMs"].sum()
    print(name, landings.height, "runs", (run_ms - steps_ms) / 3.6e6, "of", run_ms / 3.6e6, "h", (run_ms - steps_ms) / run_ms)
```

- The owner's figure is 3.8 of 9.4 h, 40%. It takes the runs by their own time and so holds 2 landings more, of `perf-next` waves begun before the period
- A landing run had two steps, `gates.sh --reuse` and `gates.sh --changed --reuse desktop`. Since `factory.yaml` names the single `gates.sh --reuse --with-changed-desktop`, it has one step under this new command text, which includes a desktop build. The number of runs and the block stay comparable, only a comparison by step name needs the texts matched. A fall may come from this switch as well as from the plan

## Did repeated changelog turns fall?

- State: open
- Count: the block below, after the round's block: the wake-ups with reason `changelog`, each above a wave's first is a repeat
- Baseline: 15 of 53 turns repeated, in 9 of the 38 waves with such a turn, $65.54 for all 53, 2026-12-27T01:39Z to 2026-12-28T07:00Z
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
for name, side in sides.items():
    wake_ups = side.select("wakeUps").explode("wakeUps").drop_nulls().unnest("wakeUps")
    turns = wake_ups.filter(pl.col("reason") == "changelog")
    repeats = turns["count"] - 1
    print(name, repeats.sum(), "repeats of", turns["count"].sum(), "turns,", (repeats > 0).sum(), "of", turns.height, "waves, $", turns["cost"].sum())
```

- The same as the owner's figures. The cost of the repeats alone is not recorded: at equal cost per turn within a wave it is $27.13
- A turn cut short and run again also counts as a repeat
- The week before prints 0 turns: unknown, its waves hold no wake-up with this reason

## Did waves stop blocking on used-up conflict tasks?

- State: open
- Count: the block below, after the round's block, from the waves' logs, as no stored record holds why a wave blocked: distinct waves whose `detail` says that their conflict tasks are used up
- Baseline: 3 waves, of all waves declared and blocked from 2026-12-27T01:39Z to 2026-12-28T07:00Z
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
periods = {name: (side["beganAt"].min(), side["mergedAt"].max()) for name, side in sides.items()} | {"baseline": (FROM, TO)}
for log in sorted((FACTORY / "waves").glob("*/wave.jsonl")):
    events = [json.loads(line) for line in log.read_text().splitlines()]
    declared_at = datetime.fromisoformat(events[0]["at"])
    for event in events:
        at, data = datetime.fromisoformat(event["at"]), event["data"]
        if data.get("stage") != "blocked" or data.get("reason") != "conflict":
            continue
        for name, (start, end) in periods.items():
            is_of_side = log.parent.name in sides[name]["wave"] or start <= declared_at
            if is_of_side and at <= end:
                print(name, log.parent.name, at, data["detail"][-120:])
```

- The same as the owner's figure: `code-cleanup/specification-296`, `-300` and `-302`, all merged later. `-302` blocked twice
- It covers unmerged waves on purpose: one that blocks for good never reaches a side. For `after` it takes those declared since the side's first wave began. A removed wave has no log any more
- The week before has 1 such wave, `877eee75` on 2026-12-24
- The block prints every block for a conflict, since the wording can change: read the `detail`. Conflicts in protected files or resolved by hand are other causes, as both printed ones of 2026-12-25 are

## Did scout cost per merged task fall, and the failed `map_write` calls per scout?

- State: open
- Count: the block below, after the round's block: the cost from the stored records, the refused calls from the scouts' transcripts, as the records hold failed calls without their tool
- Baseline: $0.25 per merged task, $101.26 for the 112 recorded scouts and 400 merged tasks; 1.03 failed `map_write` calls per map update scout, 112 of 1,110 calls of 109 scouts; both 2026-12-27T01:39Z to 2026-12-28T07:00Z
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
def results_of(scout: Path) -> list[dict]:
    """The tool results in the transcripts of a scout's sessions."""
    sessions = sum(json.loads((scout / "session/thread.json").read_text()).values(), [])
    transcripts = [next(SESSIONS.glob(f"*/*_{session}.jsonl")) for session in sessions]
    messages = [json.loads(line).get("message") or {} for file in transcripts for line in file.read_text().splitlines()]
    return [message for message in messages if message.get("role") == "toolResult"]

def is_map_update(scout: Path) -> bool:
    declaration = json.loads((scout / "scout.jsonl").read_text().splitlines()[0])
    return declaration["data"]["concern"].startswith("Map update of the wave's change")

for name, side in sides.items():
    recorded = of_side(agents, side).filter(pl.col("role") == "scout")
    print(name, recorded.height, "recorded scouts $", recorded["cost"].sum(), "per merged task", recorded["cost"].sum() / side["mergedTasks"].sum())
    folders = [folder for wave in side["wave"] for folder in (FACTORY / "scouts").glob(f"wave-{wave}/*")]
    results = [results_of(folder) for folder in folders if is_map_update(folder)]
    for tool in ("map_write", "map_read"):
        calls = [result for scout in results for result in scout if result["toolName"].endswith(tool)]
        print("  map update scouts", len(results), tool, sum(bool(call.get("isError")) for call in calls), "failed of", len(calls))
```

- Scouts covered: the cost holds every scout the records name for the waves of a side, 109 map update scouts and 3 others in the baseline. The calls hold the map update scouts alone. Scouts started outside a wave are in neither, and the records are known to undercount scouts (SKILL.md, traps)
- The owner's cost is the same. His count of 2026-12-28, about 17:30 local time, has the same 109 scouts, $99.15 and 1,110 and 1,381 calls, as none started between the period's end and then, but 110 failed `map_write` calls instead of 112. Why is not settled. Failed `map_read` calls: 38 in both
- `factory plans.report` lists failed calls of scouts too, but not how many calls or scouts there were, and leaves out waves outside a plan
- Map update scouts began with `factory-lean`: the week before has none, and its $0.05 per merged task is no baseline

## Do waves of 1-3 tasks cost more per merged task than before factory-lean?

- State: open
- Count: the block below, after the round's block: cost of the waves with 1 to 3 merged tasks, divided by these tasks
- Baseline: $3.68, 14 waves with 22 merged tasks, 2026-12-27T01:39Z to 2026-12-28T07:00Z; before `factory-lean` $2.18, 99 waves with 152 merged tasks, in the 7 days before
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

```python
for name, side in sides.items():
    small = side.filter(pl.col("mergedTasks").is_between(1, 3))
    merged_tasks = small["mergedTasks"].sum()
    print(name, small.height, "waves", merged_tasks, "merged tasks $", small["cost"].sum() / merged_tasks)
    roles = of_side(agents, small).group_by("role").agg(per_merged_task=pl.col("cost").sum() / merged_tasks)
    print(roles.sort("role"))
```

- The same as the owner's figures
- Judge `after` against the week before, the side without `factory-lean`. Of the $1.50 more, scouts are $0.55, coders $0.55, reviewers $0.24 and orchestrators $0.19
- 14 waves are few, and 40 waves hold about as many small ones: below 30 small waves the entry stays open and gets a later `Answerable from`

## Does a reviewer's peak context grow on the same model and wave size?

- State: open
- Count: the block below, after the round's block: median `peakContext` of the reviewers by model and merged tasks of their wave
- Baseline: the table below, 42 reviewers, 2026-12-27T01:39Z to 2026-12-28T07:00Z, and 144 on the same model in the 7 days before
- Answerable from: the first 40 waves that merged on the version with the plan `factory-round-2026-12-28`
- Result:

| Merged tasks of the wave | Week before | Baseline |
|---|---|---|
| 1-3 | 87,926 (38 reviewers) | 96,987 (13) |
| 4-10 | 193,107 (53) | 211,211 (17) |
| 11 or more | 315,937 (53) | 377,597 (12) |

```python
wave_size = pl.col("mergedTasks").cut([3, 10], labels=["1-3", "4-10", "11+"])
for name, side in sides.items():
    reviewers = of_side(agents, side).filter(pl.col("role") == "reviewer").unnest("figures")
    sized = reviewers.join(side.select("wave", size=wave_size), on="wave")
    by_model_and_size = sized.group_by("model", "size").agg(pl.len(), pl.col("peakContext").median())
    print(name, by_model_and_size.sort("model", "size"))
```

- The table holds `claude-opus-5-6` alone, the reviewer since 2026-12-23. 96 reviewers of the week before ran on `claude-opus-5-5` with a median of 40,730: never compare across the two
- 12 to 17 reviewers per size are few: a difference as small as the one in the table needs more waves

## Which share of the reviews' findings is fixed, rejected and accepted as rejected, overruled or left open, by severity and model?

- State: open
- Count: the first block of [sections/reviews.md](sections/reviews.md), "Reviews: what became of the findings", after a full export
- Baseline: unknown: none of the 2,568 findings from 2026-11-29 to 2026-12-28 has a recorded answer, settlement or ruling, and no workspace review is recorded
- Answerable from: 100 critical and high findings with an outcome (`known`) for one model, not before 2027-01-18
- Result:

## Which share of the translated reviews passes all six questions, by translating model?

- State: open
- Count: the weekly sample of [sections/reviews.md](sections/reviews.md), "Translations: a judged weekly sample", up to 20 per model and week, judged and counted as written there
- Baseline: unknown: no translation is recorded yet on 2026-12-28
- Answerable from: 80 judged translations of one model from finished weeks, not before 2027-02-01
- Result:

**Round of 2027-01-01.** The next two entries ask whether the plan `gigachad-bot/factory-round-2027-01-01` ended two faults. Both take only what ran on a release that holds the plan:

- Set `ROUND_LANDED` to the commit in `stage: landed <commit> on master` of `factory plans.report '{"plan":"gigachad-bot/factory-round-2027-01-01"}'`. While the stage is `open`, neither is answerable. After a rewrite of master's history add the commit's new form
- A task or session is of such a release when every launch fact of it under `~/.pi/agent/factory/run-facts/` names a `release` with that commit as an ancestor. A task's facts are those whose `agent` ends in its id. A session's transcript id leads through a `thread.json` of the factory to the `session` of its facts; without one, as for removed work, it is left out
- Run this in a checkout, then the entry's block behind it
- For a baseline, delete the `assert` line, replace the block's `select` with `lambda _: True` and limit the period in the block's loop or list:
  - Task texts: logs whose first `--- runner started <time>` line is before 2027-01-01T13:01Z, and the older logs without such a line
  - First messages: transcripts whose file name starts with a date (`path.name[:10]`) from 2026-12-28 to 2027-01-01

```python
import json, subprocess
from functools import cache
from pathlib import Path

ROUND_LANDED = ()  # the plan's landing commits, as strings
FACTORY, SESSIONS = Path.home() / ".pi/agent/factory", Path.home() / ".pi/agent/sessions"
assert ROUND_LANDED, "Set ROUND_LANDED"

@cache
def is_ancestor(commit: str, release: str) -> bool:
    code = subprocess.run(["git", "merge-base", "--is-ancestor", commit, release]).returncode
    if code > 1:
        raise ValueError(f"git does not know {commit} or {release}")
    return code == 0

def is_on_plan(releases: set) -> bool:
    held = [release is not None and any([is_ancestor(commit, release) for commit in ROUND_LANDED]) for release in releases]
    return bool(held) and all(held)

of_task, of_session, thread_of = {}, {}, {}
for path in (FACTORY / "run-facts").glob("**/*.jsonl"):
    for line in path.read_text().splitlines():
        fact = json.loads(line)
        if fact.get("fact") == "launch":
            of_task.setdefault(fact["agent"].split(":", 1)[-1], set()).add(fact.get("release"))
            of_session.setdefault(fact["session"], set()).add(fact.get("release"))
# Explicit depths: a recursive search walks into the worktrees of the session folders.
for layout in ("waves/*/*", "scouts/*/*/session", "workspace-reviews/*/*", "workspace-lands/*/*", "architects/*/*", "sessions/*"):
    for path in FACTORY.glob(f"{layout}/thread.json"):
        for session, threads in json.loads(path.read_text()).items():
            thread_of |= dict.fromkeys(threads, session)
```

## Do task texts reach their agents unchanged?

- State: open
- Count: the block below, after the block above: task logs (`~/.pi/agent/factory/tasks/<id>.log`) that hold systemd's warning `evaluates to an empty string`, of all task logs
- Baseline: 203 of 4,224 logs, on 2027-01-01; 5 of them of tasks of 2026-12-30 and 9 of 2027-01-01. Expected: 0. Runners were started by `systemd-run` with variable expansion on (`src/base/spawn.ts` of the factory)
- Answerable from: 30 tasks of the plan's releases whose texts hold `${`, the ones that can show it: 190 of all 231 such tasks had the warning on 2027-01-01
- Result:

```python
select = lambda task: is_on_plan(of_task.get(task, set()))
logs = [log for log in (FACTORY / "tasks").glob("*.log") if select(log.stem)]
warned = sum("evaluates to an empty string" in log.read_text(errors="replace") for log in logs)
texts = [[path for path in (log.with_suffix(".start"), log.with_suffix(".inbox")) if path.exists()] for log in logs]
exposed = sum(any("${" in path.read_text(errors="replace") for path in paths) for paths in texts)
print(warned, "of", len(logs), "logs warn;", exposed, "tasks hold ${")
```

## Do sessions still hold their first message more than once after a rate limit?

- State: open
- Count: the block below, after the block above: sessions in `~/.pi/agent/sessions` whose first user message comes again behind an assistant entry with an `errorMessage` of 429; tokens are the characters of the message as JSON / 4, per repeat
- Baseline: 13 of 1,532 sessions, 1.15M repeated tokens, up to 316k (session dddbb8da-9547-46f4-b606-b12b2810939d), 2026-12-28 to 2027-01-01. Expected: 0. A read-only role's rerun sent its brief again (`src/agents/role-child.ts` of the factory)
- The block gives 16 sessions and 1.11M there, the same 316k: 10 hold a whole brief again (1.10M), 5 orchestrators their 202-character pointer to the brief and `21e9a106` a 1k list of news. How the 13 were counted is not recorded, and no rule found gives them
- Answerable from: 50 sessions of the plan's releases that went on after a 429, the ones that can show it: 175 of the baseline period's sessions did
- Result:

```python
select = lambda session: is_on_plan(of_session.get(thread_of.get(session, session), set()))
total = went_on = 0
repeated = []
for path in SESSIONS.glob("*/*.jsonl"):
    session = path.stem.split("_", 1)[-1]
    if not select(session):
        continue
    first, is_limited, has_gone_on, repeats = None, False, False, 0
    for line in path.read_text(errors="replace").splitlines():
        message = json.loads(line).get("message")
        if not message:
            continue
        has_gone_on |= is_limited
        if message["role"] == "assistant":
            is_limited = "429" in message.get("errorMessage", "")
        elif message["role"] == "user":
            content = message["content"]
            text = content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
            repeats += is_limited and text == first
            first = text if first is None else first
    total += 1
    went_on += has_gone_on
    if repeats:
        repeated.append((len(json.dumps(first)) * repeats / 4, session))
print(len(repeated), "of", total, "sessions,", went_on, "went on after a 429,", sum(tokens for tokens, _ in repeated), "tokens", max(repeated, default=None))
```

## Are orchestrators still refused when they give a task's key as `id`?

- State: open
- Count: the block below, after `from frames import *` and the block `Round of 2027-01-01`: orchestrators' `tasks.get` and `tasks.diff` calls refused as `not_found: no task has an id starting with "<key>"` (the baseline's text) or `not_found: no task has the key "<key>" or an id starting with it` (the text with the plan), of all their factory calls. Either text for 8 hex characters, or for more of a full id, is a made-up or removed id and no case. Under the new text a made-up key is no case either: the block prints the refused keys, take out those no wave has
- Baseline: 79 of 1,328 factory calls, 2026-12-28 to 2027-01-01 (0 of 923 on 2026-12-26 and 27). Expected: 0. Counted again on 2027-01-01 at 13:48 UTC, the period not over: 79 of 1,340. Since `056ebceab7` (2026-12-27) an orchestrator's reads are no longer bound to its own wave
- Answerable from: 50 `tasks.get` or `tasks.diff` calls of orchestrators that give a key as `id`, on releases that hold the plan, the ones that can show it: 83 of the baseline period's calls did
- Result:

```python
import re

select = lambda session: is_on_plan(of_session.get(thread_of.get(session, session), set()))
FROM, TO = datetime(2026, 12, 28, tzinfo=UTC), datetime.now(UTC)  # the baseline: TO is 2027-01-02, select always true
calls = (toolCalls.filter(pl.col("tool") == "factory", pl.col("role") == "orchestrator", pl.col("at") >= FROM, pl.col("at") < TO)
    .join(toolCallTexts.select("session", "call", "arguments", "failure"), on=["session", "call"], how="left").collect())
total = by_key = 0
refused, apart = [], []
for row in calls.iter_rows(named=True):
    if not select(row["session"]):
        continue
    total += 1
    arguments, failure = row["arguments"] or "", row["failure"] or ""  # long arguments are cut off: no JSON
    key = re.search(r'"id":\s*"([^"]*)"', arguments)
    if not re.search(r'"action":\s*"tasks\.(get|diff)"', arguments) or not key or re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f-]*)?", key[1]):
        continue
    key = key[1]
    by_key += 1
    refusals = (f'no task has an id starting with "{key}"', f'no task has the key "{key}" or an id starting with it')
    if any(refusal in failure for refusal in refusals):
        refused.append(key)
    elif failure:
        apart.append(failure[:200])
print(len(refused), "of", total, "factory calls;", by_key, "give a key; refused keys:", refused, "; other failures of these:", apart)
```

- A key that fits several tasks is refused by design, with another text: it is among the other failures and counted apart

## Are coders still refused for answering a finding that their request names?

- State: open
- Count: the block below, after `from frames import *` and the block `Round of 2027-01-01`: refused `coder_done` calls with `findings.<n>.finding: <id> was not given` where the brief's part `## Your task` names one of these ids, of all refused `coder_done` calls. Named: the id stands there, or its number in a list behind `finding` or `findings`
- Baseline: 28 of 42 refusals of `coder_done`, 2026-12-28 to 2027-01-01. Expected: 0. Counted again on 2027-01-01 at 13:48 UTC, the period not over: 29 of 45 (25 when every refused id has to be named), of 30 refusals for a finding not given. The rule behind 28 is not recorded. The 5 with an unnamed id hold lists such as `the parts of 161 and 223`, which the block's pattern does not read
- Answerable from: 30 `coder_done` calls of tasks whose request names a finding, on releases that hold the plan, the ones that can show it: 256 of the baseline period's 557 calls were such
- Result:

```python
import re

select = lambda session: is_on_plan(of_session.get(thread_of.get(session, session), set()))
FROM, TO = datetime(2026, 12, 28, tzinfo=UTC), datetime.now(UTC)  # the baseline: TO is 2027-01-02, select always true
# The pattern by which the factory reads finding numbers in a request (`src/agents/context-map.ts`).
NUMBERS = re.compile(r"\bfinding-(\d+)|\bfindings?(?=[\s:])(?:[^\d\n.;]*:)?[ \t]*(\d+(?:[ \t,]+(?:and[ \t]+)?\d+)*)(?!\d|-\d)", re.I)
calls = (toolCalls.filter(pl.col("tool") == "coder_done", pl.col("at") >= FROM, pl.col("at") < TO)
    .join(toolCallTexts.select("session", "call", "failure"), on=["session", "call"], how="left").collect())
paths = {path.stem.split("_", 1)[-1]: path for path in session_files()}

@cache
def request(session: str) -> tuple[str, set]:
    entries = read_entries(paths[session]) or [] if session in paths else []
    messages = [entry["message"] for entry in entries if entry["type"] == "message"]
    content = next((message["content"] for message in messages if message["role"] == "user"), "")
    text = content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
    found = re.search(r"^## Your task$(.*?)(?=^## |\Z)", text, re.M | re.S)
    part = found[1] if found else ""
    return part, {number for single, many in NUMBERS.findall(part) for number in re.findall(r"\d+", single or many)}

def is_named(finding: str, session: str) -> bool:
    part, numbers = request(session)
    number = re.fullmatch(r"(?:finding-)?(\d+)", finding)
    return number[1] in numbers if number else finding in part

total = refused = named = exposed = 0
for row in calls.iter_rows(named=True):
    session = row["session"]
    if not select(session):
        continue
    total += 1
    exposed += bool(request(session)[1])
    if row["outcome"] == "refused":
        refused += 1
        ids = re.findall(r"findings\.\d+\.finding: (\S+) was not given", row["failure"])
        named += any(is_named(finding, session) for finding in ids)
print(named, "of", refused, "refusals;", exposed, "calls of", total, "whose request names a finding number")
```

## Do landing runs still fail on a test that the tasks' own checks could have run in seconds?

- State: open
- Count: the block below, after the block `**Round of 2027-01-01.**` and in the same run: it lists the failed landing runs with the test files of their `rerun:` lines. Judge each file as written under the block and count the runs with at least one file that counts
- Baseline: 5 of 49 landing runs (7 failed in all), waves of gigachad-bot begun from 2026-12-28T19:13Z, runs until 2027-01-01T12:11Z; expected 0
- Answerable from: 49 landing runs of waves whose branch began with the landing of the plan `factory-round-2027-01-01` in it
- Result:

```python
from frames import *
import json, re
from pathlib import Path

BEGUN_FROM, RUN_UNTIL = datetime(2026, 12, 28, 19, 13, tzinfo=UTC), datetime(2027, 1, 1, 12, 11, tzinfo=UTC)
WAVES_DIR = Path.home() / ".pi/agent/factory/waves"

def events_of(wave: str) -> list[dict]:
    log = WAVES_DIR / wave / "wave.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

landings = gates.filter(pl.col("kind") == "landing").join(waves.select("wave", "tag", "beganAt"), on="wave").sort("startedAt")
logs = {wave: events_of(wave) for wave in landings["wave"].unique()}
print("waves without a log, left out:", [wave for wave, events in logs.items() if not events])
declared = {wave: events[0]["data"] for wave, events in logs.items() if events}
ours = [wave for wave, data in declared.items() if data["repo"].endswith("/gigachad-bot")]
landings = landings.filter(pl.col("wave").is_in(ours))
# `base` is the commit the wave's branch began with.
on_plan = [wave for wave in ours if any(is_ancestor(commit, declared[wave]["base"]) for commit in ROUND_LANDED)]
sides = {
    "baseline": landings.filter((pl.col("beganAt") >= BEGUN_FROM) & (pl.col("startedAt") <= RUN_UNTIL)),
    "after": landings.filter(pl.col("wave").is_in(on_plan)).head(49),
}
for name, runs in sides.items():
    failed = runs.filter(pl.col("outcome") != "passed")
    print(name, failed.height, "failed of", runs.height, "landing runs")
    for run in failed.iter_rows(named=True):
        entry = next(
            event for event in logs[run["wave"]]
            if event["data"].get("kind") == "gate" and any(step["exitCode"] for step in event["data"]["steps"])
            and datetime.fromisoformat(event["at"]) >= run["startedAt"]
        )
        tail = "".join(step["outputTail"] + "\n" for step in entry["data"]["steps"] if step["exitCode"])
        print(" ", run["tag"], entry["at"], re.findall(r"^(?:rerun|gate-reruns):.*", tail, re.M))
        print("   ", re.findall(r"^(?:\(fail\)|FAILED) .*", tail, re.M))
```

A file of a `rerun:` line counts when both hold:

- The whole file, run alone with `factory/gates.sh --again <file>`, takes under 10 s by the test runner's own time (bun's `Ran ... [x s]`, pytest's `in x s`), not by the script's wall time
- No failing case of it took 10 s or more in the failed run, as one that ends at its time limit does

- Flaky files stand in `gate-reruns:` under `flaky`, not in `rerun:`, and count nowhere. A failed step without a test file, such as types, counts nowhere either. A `rerun:` line that names a whole step: read the step's log, which the tail names, while it exists
- Baseline as the block gives it: the same 5 of 49. Counted: `specification-338` (second failed run: `role-child.test.ts`, `tool-server.test.ts`), `-339` and `-363` (`area-order.test.ts`), `-344` (`tests/test_deploy_units.py`), `-360` (`answers.test.ts`). Not counted: `-333` (`wave-review.test.ts`, 18 s alone) and the first failed run of `-338` (`sync.test.ts`, whose case ended at its 60 s limit)
- The file times are of 2027-01-01, unloaded. `role-child.test.ts` and `tool-server.test.ts` test the factory's behaviour, not the repository as a whole: say so when a failure of `after` is of this kind, as the check judged here runs the quick tests about the repository as a whole that the changed paths can break, besides the task's own
- `gates.sh` comes from the repository, not from the factory's release: a wave runs the check of the commit its branch began with, so its `releases` say nothing here
