/** The insights namespace: `insights`, the waves' tables aggregated (`stats/insights.ts`, contracts insights-answer and insights-sections); its card is `insightsCard`. */
import { opt, str } from "harness-bridge/schema";
import { action, namespace, WAVE_ID } from "./action.ts";
import { insights } from "../stats/insights.ts";
import { insightsCard } from "../stats/insights-card.ts";

export const INSIGHTS = namespace({
  name: "insights",
  actions: {
    insights: action({
      summary: "Show the waves' figures aggregated: over all waves what stands out in the last 7 days against the 28 before, totals, per role, per task, outliers, context cost, runtime breakdown, tool input, orchestration overhead, parallelism, failed calls, waiting, waits for a folder, provider errors, per machine the CPU, core wait, memory and processes of commands and agents, where each task's time went with its discarded work and, over all waves, the trend per landed plan and the specifications' inputs against their outcome",
      help: "- Without wave: every ended wave with a kept table; with wave: that wave, a live one computed now, with its agents' lanes\n- Text: over all waves first what stands out (`Stands out since ...`, a line per finding, none when nothing does); the totals, one line per role (agents, cost, median wall time, output tokens, turns, failed calls), per role and metric, the count of outliers (wall time or output above Q3 + 1.5 × IQR of their role) and the 3 largest, and, over all waves, one line per landed plan; then context per role, runtime parts with gates and slowest steps, tool input per role, orchestration overhead, parallelism, failed tool calls, waiting per role, waits for a folder per role (for a reading role also whether the cap on reading folders was reached), provider errors and, over all waves, each specification's inputs against its outcome; last, per machine of the window, the commands with the most CPU time (runs, runs per hour, CPU, cores used and core wait as median / 95th percentile, peak memory and processes), usage per role, the shares of time stalled for a core (machine, heavy commands, agents) or memory, the lowest available memory and the sampler's own CPU, and the tasks whose discarded rounds cost most with their time split\n- Run-facts figures are null or unknown for a wave that predates the run facts (`facts.uncovered`)\n- An orchestrator's call reads its own wave whatever it passes\n- Answers the Insights `{version, scope, at, waves, estimated, totals, tasks, roles, taskBox, lanes, trend, facts, context, runtime, toolInput, overhead, parallelism, failures, probes, waiting, folderWaits, errors, specifications, machine, taskTimes, summary}`; costs in dollars and times in ms, unrounded, null when unknown\n- from and to bound the `machine` section alone; every other section follows the scope\n- `machine` is `{from, to, machines}`, each machine `{machine, commands, roles, tasks, waves, stalled, pressure, samples, recorderCpuMs}`; `pressure` holds the stalled shares, available memory, running agents and heavy commands over time\n- `taskTimes`: per task `{wave, key, queuedMs, modelMs, toolsMs, testsMs, reviewMs, rounds, discarded}`; a round is discarded when gates, tests, a review or a protected file rejected it, or its task ended without a merge\n- `summary`: `{from, baselineFrom, recentTasks, baselineTasks, isTooSmall, isBaselineTooSmall, findings, days, costliest}`, null with wave; `isTooSmall`: too little ran for any finding, `isBaselineTooSmall`: too little ran before to call anything better or worse\n- An unknown figure is null, in the text unknown, never 0; machines and usage are recorded only since the factory measures them\n- Refused (not_found): no wave matches wave\n- Refused (invalid): from or to is no time, or from is after to",
      params: {
        wave: opt(WAVE_ID),
        from: opt(str({ description: "ISO time the machine section starts at. Default: the wave's start; over all waves 7 days before to" })),
        to: opt(str({ description: "ISO time the machine section ends before. Default: an ended wave's end, else now" })),
      },
      mutates: false,
      run: (params) => insights(params),
      view: (result) => insightsCard(result),
    }),
  },
});
