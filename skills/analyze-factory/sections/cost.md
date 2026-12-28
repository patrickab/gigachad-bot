# Cost per role and model

**Why did the cost per merged task change?** Go in this order:

1. Which role moved, and by more agents or dearer ones:
   ```python
   cost, merged = pl.col("cost").sum(), pl.col("periodMerged").first()
   print(agents.drop_nulls("period").group_by("role", "period").agg(
       pl.len(), cost_known=pl.col("cost").count(), cost_per_merged=cost / merged, agents_per_merged=pl.len() / merged,
       cost_per_agent=cost / pl.len(), turns_per_agent=field("figures.turns").sum() / pl.len(),
   ).sort("role", "period"))
   ```
2. Is it lasting? Lasting is most days above the days before, not one dear day:
   ```python
   print(waves.drop_nulls("cost").group_by(day=pl.col("beganAt").dt.date()).agg(
       pl.col("mergedTasks").sum(), cost_per_merged=pl.col("cost").sum() / pl.col("mergedTasks").sum(),
   ).filter(pl.col("mergedTasks") > 0).sort("day").tail(14))
   ```
3. Price or volume? `per_weighted` is dollars per million tokens weighted by their usual price ratio (input 1, cache write 1.25, cache read 0.1, output 5). The same before and after means volume. The last columns say which tokens, per merged task:
   ```python
   cost, merged = pl.col("cost").sum(), pl.col("periodMerged").first()
   read, write = field("figures.input.cacheRead").sum() * 0.1, field("figures.input.cacheWrite").sum() * 1.25
   output, uncached = field("figures.output.total").sum() * 5, field("figures.input.uncached").sum()
   print(agents.drop_nulls(["period", "figures", "model"]).group_by("role", pl.col("model").str.split("/").list.last(), "period").agg(
       pl.len(), cost_per_agent=cost / pl.len(), per_weighted=cost / (read + write + output + uncached) * 1e6,
       read=read / merged, write=write / merged, output=output / merged,
   ).filter(pl.col("len") >= 10).sort("role", "model", "period"))
   ```
   - Dollars per weighted token rose: price, another model
   - Cache reads: turns or context size, `context.md`. Cache writes: large new content or an expired cache, `context.md`. Output: more or larger work, or `rework.md`
4. Go into the role that moved most:
   - **Coder:** larger tasks or dearer agents? Changed lines and turns are medians. Then `rework.md` and `tools.md`
     ```python
     print(agents.drop_nulls(["period", "figures"]).filter(pl.col("role") == "coder").group_by("tier", "period").agg(
         pl.len(), cost_per_agent=pl.col("cost").sum() / pl.len(), lines_changed=field("coder.linesChanged").median(),
         turns=field("figures.turns").median(),
     ).sort("tier", "period"))
     ```
   - **Reviewer:** the final review of a wave the user sees drives the running app in a browser, the others only read
     ```python
     used_browser = field("figures.tools").list.eval(pl.element().struct.field("tool") == "browser").list.any()
     cost = pl.col("cost").sum()
     print(agents.drop_nulls(["period", "figures"]).filter(pl.col("role") == "reviewer").group_by("period", used_browser=used_browser).agg(
         pl.len(), cost_per_merged=cost / pl.col("periodMerged").first(), cost_per_agent=cost / pl.len(),
         turns_per_agent=field("figures.turns").mean(),
     ).sort("period", "used_browser"))
     ```
   - **Orchestrator:** `orchestration.md`
5. Read a wave whole: `factory insights '{"wave":"<tag>"}'`. The dearest per task (outliers against the median wave):
   ```bash
   factory insights --json | jq -r '.summary.costliest[] | .tag + ": " + .figure'
   ```
   The dearest in total:
   ```python
   print(waves.filter(pl.col("period") == "recent").drop_nulls("cost").sort("cost", descending=True).head(5)
       .select("tag", "cost", "orchestratorCost", "reviewCost"))
   ```

**Misleads**
- What stands out under a role's model names only the dearest and the cheapest model. The most used one can lie between them and is missing: use step 3
- One reviewer and one orchestrator exist per wave, so their `cost_per_agent` grows with the tasks in it. Compare them per merged task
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
