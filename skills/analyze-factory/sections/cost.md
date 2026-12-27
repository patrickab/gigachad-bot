# Cost per role and model

**Why did the cost per merged task change?** Go in this order:

1. Which role moved, and by more agents or dearer ones:
   ```bash
   jq -r --slurpfile i insights.json '{recent: $i[0].summary.recentTasks, before: $i[0].summary.baselineTasks} as $merged
     | ["role", "period", "$/merged", "agents/merged", "$/agent", "turns/agent"],
       (group_by([.role, .period])[] | length as $n | $merged[.[0].period] as $m | (map(.cost // 0) | add) as $c
        | [.[0].role, .[0].period] + ([$c / $m, $n / $m, $c / $n, (map(.figures.turns // 0) | add) / $n] | map(. * 100 | round / 100)))
     | @tsv' agents.json | column -t -s "$(printf '\t')"
   ```
2. Is it lasting? Lasting is most days above the days before, not one dear day:
   ```bash
   jq -r '.summary.days[-14:][] | [.day, .tasks, (.costPerTask * 100 | round / 100)] | @tsv' insights.json
   ```
3. Price or volume? `$/weighted` is dollars per million tokens weighted by their usual price ratio (input 1, cache write 1.25, cache read 0.1, output 5). The same before and after means volume. The last columns say which tokens, per merged task:
   ```bash
   jq -r --slurpfile i insights.json '{recent: $i[0].summary.recentTasks, before: $i[0].summary.baselineTasks} as $merged
     | def sum(f): map(f // 0) | add;
     ["role", "model", "period", "agents", "$/agent", "$/weighted", "weighted:read", "write", "output"],
       (map(select(.figures and .model)) | group_by([.role, .model, .period])[] | select(length >= 10) | length as $n | $merged[.[0].period] as $m
        | (sum(.figures.input.cacheRead) * 0.1) as $r | (sum(.figures.input.cacheWrite) * 1.25) as $w | (sum(.figures.output.total) * 5) as $o
        | [.[0].role, (.[0].model | split("/")[-1]), .[0].period, $n, (sum(.cost) / $n * 100 | round / 100),
           (sum(.cost) / ($r + $w + $o + sum(.figures.input.uncached)) * 1e8 | round / 100)] + ([$r, $w, $o] | map(. / $m | round)))
     | @tsv' agents.json | column -t -s "$(printf '\t')"
   ```
   - Dollars per weighted token rose: price, another model
   - Cache reads: turns or context size, `context.md`. Cache writes: large new content or an expired cache, `context.md`. Output: more or larger work, or `rework.md`
4. Go into the role that moved most:
   - **Coder:** larger tasks or dearer agents? Changed lines and turns are medians. Then `rework.md` and `tools.md`
     ```bash
     jq -r 'def median(f): map(f) | map(select(. != null)) | sort | .[length / 2 | floor];
       map(select(.role == "coder" and .figures)) | group_by([.tier, .period])[]
       | [.[0].tier, .[0].period, length, ((map(.cost // 0) | add) / length * 100 | round / 100), median(.coder.linesChanged), median(.figures.turns)] | @tsv' agents.json
     ```
   - **Reviewer:** the final review of a wave the user sees drives the running app in a browser, the others only read
     ```bash
     jq -r --slurpfile i insights.json '{recent: $i[0].summary.recentTasks, before: $i[0].summary.baselineTasks} as $merged
       | map(select(.role == "reviewer" and .figures)) | group_by([.period, (.figures.tools.browser != null)])[]
       | (map(.cost // 0) | add) as $c | [.[0].period, (if .[0].figures.tools.browser then "browser" else "reading" end), length]
         + ([$c / $merged[.[0].period], $c / length, (map(.figures.turns) | add) / length] | map(. * 100 | round / 100)) | @tsv' agents.json
     ```
   - **Orchestrator:** `orchestration.md`
5. Read a wave whole: `factory insights '{"wave":"<tag>"}'`. The dearest per task first (`summary.costliest` holds outliers per task, against the median wave), then the dearest in total:
   ```bash
   jq -r '.summary.costliest[] | .tag + ": " + .figure' insights.json
   jq -r '.summary.from as $f | [.measures[] | select(.startedAt != null and .startedAt >= $f and .cost)] | sort_by(-.cost)[:5][] | [.tag, .cost, .orchestratorCost, .reviewCost] | @tsv' insights.json
   ```

**Misleads**
- What stands out under a role's model names only the dearest and the cheapest model. The most used one can lie between them and is missing: use step 3
- One reviewer and one orchestrator exist per wave, so their `$/agent` grows with the tasks in it. Compare them per merged task
- A dear model gets the hard tasks: its cost per task is no model comparison. Changed lines tell size, not difficulty
- More, smaller tasks lower the cost per task without saving anything. Check tasks per wave in `planning.md`

**Baselines** ($ per merged task)

| Role | Before | Recent | What moved it |
|---|---|---|---|
| All | 1.90 | 3.15 | volume: dollars per weighted token stayed or fell |
| Coder | 0.89 | 1.43 | larger changes (median changed lines: small tier 17 to 73, big tier 199 to 281), about as many agents per task |
| Reviewer | 0.27 | 0.69 | the browser: 122 of 239 reviewers used it, $8.33 each and $0.58 per merged task. The others $1.71 |
| Orchestrator | 0.67 | 0.95 | cache writes, with fewer orchestrators per task |
| Scout, documenter | 0.07 | 0.08 | |

- opus-5-5 gave way to opus-5-6 and sonnet-5-5 to sonnet-5-6 on 2026-12-23: a cost per agent then also holds everything else that changed that week
- `claude-fable-5-2` as orchestrator costs about twice as much per weighted token as opus

**Code** (`packages/agent-factory/src/`): `agents/metrics.ts` (every cost), `stats/insights-summary.ts` (what stands out), `wave/wave-table.ts`; models and tiers per role: `settings` in `factory.yaml`, `factory settings.get`
