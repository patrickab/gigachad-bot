/**
 * The card of the `insights` answer (`insights.ts`, action `actions/actions-insights.ts`): totals and roles, then a
 * block of text per section of the answer. Pure; built on `base/card.ts` with the row helpers of `views/cards.ts`.
 * - The text lists only the first items of a long section; the answer keeps all of them
 * - A wave's measures show for one wave alone: over all waves the text must not grow by a line per wave for them
 * - An unknown figure reads as unknown or `?`, never as 0
 */
import {
  CONTEXT_PART_KINDS,
  RUNTIME_PARTS,
  type CommandInsight,
  type ComparedGroup,
  type ErrorLog,
  type FiveNumbers,
  type FolderWaits,
  type InsightOutlier,
  type InsightSummary,
  type Insights,
  type LaunchComposition,
  type MachineInsight,
  type OrchestrationOverhead,
  type ParallelismInsight,
  type RoleContext,
  type RoleWaiting,
  type RuntimeBreakdown,
  type RuntimeInsight,
  type SpecificationOutcome,
  type Spread,
  type StandstillInsight,
  type TaskTime,
  type ToolFailures,
  type ToolInputShare,
  type ToolProbes,
  type UsageSum,
  type WaveComparison,
  type WaveMeasures,
} from "../answers.ts";
import { CHARS_PER_TOKEN } from "../agents/agent-contexts.ts";
import { card, type FactoryCard } from "../base/card.ts";
import { dollars, duration, kiloTokens, oneLine, plural, short } from "../base/util.ts";
import { RATE_DECIMALS, row } from "../views/cards.ts";
import { BYTES_PER_GIB, orUnknown, unmeasuredText } from "./insights-machine.ts";

const PERCENT = 100;
const knownDuration = (ms: number | null): string => (ms === null ? "?" : duration(ms));
const share = (fraction: number | null): string => (fraction === null ? "?" : `${Math.round(fraction * PERCENT)}%`);
const perTask = (value: number | null): string => (value === null ? "?" : value.toFixed(RATE_DECIMALS));
/** Outliers shown per role and metric; the answer keeps all of them (over the whole history they filled most of the text). */
const SHOWN_OUTLIERS = 3;
const OUTLIER_METRICS: readonly InsightOutlier["metric"][] = ["wallMs", "output"];

/** Per role and metric: the count of its outliers, then the `SHOWN_OUTLIERS` with the largest value. */
function outlierLines(roles: Insights["roles"]): string[] {
  const shown = (metric: InsightOutlier["metric"], value: number): string => (metric === "wallMs" ? duration(value) : String(value));
  return Object.entries(roles).flatMap(([role, insight]) =>
    OUTLIER_METRICS.flatMap((metric) => {
      const outliers = insight!.outliers.filter((outlier) => outlier.metric === metric);
      if (outliers.length === 0) return [];
      const largest = [...outliers].sort((a, b) => b.value - a.value).slice(0, SHOWN_OUTLIERS);
      const { roleMedian, threshold } = outliers[0];
      const head = `${role} ${metric}: ${plural(outliers.length, "outlier")} > ${shown(metric, threshold)} (role median ${shown(metric, roleMedian)})`;
      return [head, ...largest.map(({ agent, tag, value }) => `  ${agent} (${tag}) ${shown(metric, value)}`)];
    }),
  );
}

/** The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a line per landed plan; then a block per section. */
export function insightsCard(answer: Insights): FactoryCard {
  const { scope, totals } = answer;
  const roleLines = Object.entries(answer.roles).map(([role, insight]) => {
    const { agents, cost, wallMs, output, turns, failedCalls, probes } = insight!;
    return `${role}: ${plural(agents, "agent")}, ${dollars(cost)}, median wall ${knownDuration(wallMs.median)}, output ${output.total}, ${plural(turns, "turn")}, ${failedCalls} failed calls, ${plural(probes, "probe")}`;
  });
  const outliers = outlierLines(answer.roles);
  const trendLines = (answer.trend ?? []).map(
    (point) =>
      `${point.plan} landed ${point.landedAt}: ${plural(point.tasks, "done task")}, ${dollars(point.costPerTask)}/task, ${knownDuration(point.durationPerTask)}/task, ${perTask(point.roundsPerTask)} rounds/task, cache ${share(point.cacheShare)}`,
  );
  const totalsLine = `${plural(answer.waves, "wave")}, ${plural(totals.tasks, "task")}, ${dollars(totals.cost)}, wall ${knownDuration(totals.wallMs)}, cache ${share(totals.cacheShare)}`;
  const sections = [
    ...comparisonLines(answer.comparison ?? null),
    `Totals: ${totalsLine}`,
    ...(scope.kind === "wave" ? (answer.measures ?? []).flatMap(measureLines) : []),
    ...summaryLines(answer.summary ?? null),
    ...standstillLines(answer.standstills),
    "By role:",
    ...roleLines,
    ...handOverLines(answer.handOvers ?? {}),
    ...(outliers.length === 0 ? [] : ["Outliers:", ...outliers]),
    ...(trendLines.length === 0 ? [] : ["Trend per landed plan:", ...trendLines]),
    ...contextLines(answer.context),
    ...runtimeLines(answer.runtime),
    ...toolInputLines(answer.toolInput),
    ...overheadLines(answer.overhead),
    ...parallelismLines(answer.parallelism),
    ...failureLines(answer.failures),
    ...probeLines(answer.probes),
    ...waitingLines(answer.waiting),
    ...folderWaitLines(answer.folderWaits),
    ...errorLines(answer.errors),
    ...specificationOutcomeLines(answer.specifications),
    ...machineLines(answer.machine),
    ...discardedWorkLines(answer),
  ];
  const title = scope.kind === "wave" ? `insights of wave ${scope.tag}` : "insights of all waves";
  return card("action", "quiet", title, {
    ...(scope.kind === "wave" ? { tag: scope.tag, id: short(scope.wave) } : {}),
    rows: [...row("at", answer.at), ...row("estimated", answer.estimated)],
    text: sections.join("\n"),
  });
}

/** A line per role and path with a recorded hand-over. */
function handOverLines(handOvers: NonNullable<Insights["handOvers"]>): string[] {
  const lines = Object.entries(handOvers).flatMap(([role, paths]) =>
    Object.entries(paths).flatMap(([path, counts]) => {
      if (counts === null) return [];
      const figures = Object.entries(counts).map(([name, count]) => `${name} ${orUnknown(count, String)}`);
      return [`${role} ${path}: ${figures.join(", ")}`];
    }),
  );
  return lines.length === 0 ? [] : ["Hand-overs by role and path:", ...lines];
}

/** What stands out in the recent waves, a line per finding. */
function summaryLines(summary: InsightSummary | null): string[] {
  if (summary === null || summary.findings.length === 0) return [];
  const { from, baselineFrom, findings } = summary;
  return [`Stands out since ${from}, against ${baselineFrom} to then:`, ...findings.map(({ tone, title, detail }) => `${tone}: ${title}. ${detail}`)];
}

/** The standstills summed, then a line per plan, week and cause. */
function standstillLines({ coveredWaves, uncoveredWaves, figures }: StandstillInsight): string[] {
  const coverage = `${plural(coveredWaves, "wave")}${uncoveredWaves === 0 ? "" : `, unknown for ${uncoveredWaves} that predate the run facts`}`;
  if (figures.length === 0) return [`Standstills: ${coveredWaves === 0 ? "unknown" : "none recorded"} (${coverage})`];
  const count = figures.reduce((sum, figure) => sum + figure.count, 0);
  const ms = figures.reduce((sum, figure) => sum + figure.ms, 0);
  const lines = figures.slice(0, SHOWN_STANDSTILLS).map((figure) => `  ${figure.plan || "no plan"}, week of ${figure.week}, ${figure.cause}: ${figure.count}, ${duration(figure.ms)}`);
  const hiddenCount = figures.length - lines.length;
  return [`Standstills: ${count}, ${duration(ms)} (${coverage}), by plan, week and cause:`, ...lines, ...(hiddenCount === 0 ? [] : [`  +${hiddenCount} more`])];
}

const knownTime = (ms: number | null): string => orUnknown(ms, duration);
const knownCost = (cost: number | null): string => orUnknown(cost, dollars);
const modelsText = (models: readonly string[]): string => (models.length === 0 ? "unknown" : models.join(", "));

type WakeUp = NonNullable<WaveMeasures["wakeUps"]>[number];
type ReviewSum = WaveMeasures["reviews"][number];
const wakeUpText = ({ count, acted, cost }: WakeUp): string => `${count} (${acted} acted) ${knownCost(cost)}`;
const reviewText = ({ count, cost, ms }: ReviewSum): string => `${count} ${knownCost(cost)} ${duration(ms)}`;

/** What the wave took and cost, its wake-ups by reason and its reviews by scope. */
function measureLines({ release, releases, coderModels, startToMergeMs, workMs, queuedMs, mergeHoldMs, cost, orchestratorCost, reviewCost, wakeUps, reviews }: WaveMeasures): string[] {
  const laterReleases = releases.filter((used) => used !== release).map(short);
  const releaseText = `${orUnknown(release, short)}${laterReleases.length === 0 ? "" : `, then ${laterReleases.join(", ")}`}`;
  const wakeUpTexts = orUnknown(wakeUps, (byReason) => byReason.map((wakeUp) => `${wakeUp.reason} ${wakeUpText(wakeUp)}`).join(", "));
  const reviewTexts = reviews.map((review) => `${review.scope} ${reviewText(review)}`);
  return [
    `Start to merge: ${knownTime(startToMergeMs)}, without waiting for earlier waves ${knownTime(workMs)}; waited ${duration(queuedMs)} to start, ${duration(mergeHoldMs)} to merge`,
    `Cost: ${knownCost(cost)}, orchestrator ${knownCost(orchestratorCost)}, reviews ${knownCost(reviewCost)}; release ${releaseText}; coder models ${modelsText(coderModels)}`,
    `Wake-ups: ${wakeUpTexts}`,
    `Reviews by scope: ${reviewTexts.length === 0 ? "none" : reviewTexts.join(", ")}`,
  ];
}

const COMPARED_FIGURES: readonly { name: string; boxOf: (group: ComparedGroup) => FiveNumbers | null; shown: (value: number) => string }[] = [
  { name: "start to merge", boxOf: (group) => group.startToMergeMs, shown: duration },
  { name: "without waiting for earlier waves", boxOf: (group) => group.workMs, shown: duration },
  { name: "waited to start", boxOf: (group) => group.queuedMs, shown: duration },
  { name: "waited to merge", boxOf: (group) => group.mergeHoldMs, shown: duration },
  { name: "cost", boxOf: (group) => group.cost, shown: dollars },
  { name: "orchestrator cost", boxOf: (group) => group.orchestratorCost, shown: dollars },
  { name: "review cost", boxOf: (group) => group.reviewCost, shown: dollars },
];

/** The groups of both sides, `before -> after` per figure. */
function comparisonLines(comparison: WaveComparison | null): string[] {
  if (comparison === null) return [];
  const { split, before, after, leftOut } = comparison;
  const groupKey = ({ coderModels }: ComparedGroup): string => (coderModels === null ? "All waves" : `Coder models ${modelsText(coderModels)}`);
  const keys = new Set([...before, ...after].map(groupKey));
  const groupLines = [...keys].flatMap((key) => {
    const sides = [before, after].map((groups) => groups.find((group) => groupKey(group) === key));
    return [`${key}: ${sideBySide(sides, (group) => plural(group.waves, "wave"), "0 waves")}`, ...groupFigureLines(sides).map((line) => `  ${line}`)];
  });
  const splitText = split.release === null ? split.at : `release ${short(split.release)}, first used ${split.at}`;
  const leftOutText = [...leftOut.slice(0, SHOWN_ITEMS).map(short), ...moreThanShown(leftOut.length)].join(", ");
  return [
    `Merged waves before -> after ${splitText} (median, quartiles, n waves with the figure):`,
    ...groupLines,
    ...(leftOut.length === 0 ? [] : [`Left out, on both sides or without a known start or release: ${plural(leftOut.length, "wave")} (${leftOutText})`]),
  ];
}

type ComparedSides = readonly (ComparedGroup | undefined)[];

/** `absent`: the text of a side without such a group. */
function sideBySide(sides: ComparedSides, shown: (group: ComparedGroup) => string, absent: string): string {
  return sides.map((group) => (group === undefined ? absent : shown(group))).join(" -> ");
}

function groupFigureLines(sides: ComparedSides): string[] {
  const boxText = (box: FiveNumbers, shown: (value: number) => string) => `${shown(box.median)} (${shown(box.q1)} to ${shown(box.q3)}, n ${box.n})`;
  const figureLines = COMPARED_FIGURES.map(({ name, boxOf, shown }) => `${name}: ${sideBySide(sides, (group) => orUnknown(boxOf(group), (box) => boxText(box, shown)), "unknown")}`);
  const reasons = new Set(sides.flatMap((group) => group?.wakeUps?.byReason.map(({ reason }) => reason) ?? []));
  const scopes = new Set(sides.flatMap((group) => group?.reviews.map(({ scope }) => scope) ?? []));
  return [
    ...figureLines,
    `waves with recorded wake-ups: ${sideBySide(sides, ({ wakeUps }) => String(wakeUps?.waves ?? 0), "0")}`,
    ...[...reasons].map((reason) => `  ${reason}: ${sideBySide(sides, ({ wakeUps }) => orUnknown(wakeUps, ({ byReason }) => entryText(byReason.find((wakeUp) => wakeUp.reason === reason), wakeUpText)), "unknown")}`),
    ...[...scopes].map((scope) => `reviews ${scope}: ${sideBySide(sides, ({ reviews }) => entryText(reviews.find((review) => review.scope === scope), reviewText), "none")}`),
  ];
}

const entryText = <Entry>(entry: Entry | undefined, shown: (entry: Entry) => string): string => (entry === undefined ? "none" : shown(entry));

const PREDATES_RUN_FACTS = "unknown: its waves predate the run facts";
/** Items shown per list of a section (tools, steps, failing tools, errors); the answer keeps all of them. */
const SHOWN_ITEMS = 5;
const SHOWN_ERRORS = 10;
const SHOWN_STANDSTILLS = 10;

const ratio = (value: number | null): string => (value === null ? "?" : value.toFixed(RATE_DECIMALS));
const moreThanShown = (count: number): string[] => (count > SHOWN_ITEMS ? [`+${count - SHOWN_ITEMS} more`] : []);
const fiveNumbersText = (box: FiveNumbers, shown: (value: number) => string): string =>
  `min ${shown(box.min)}, q1 ${shown(box.q1)}, median ${shown(box.median)}, q3 ${shown(box.q3)}, max ${shown(box.max)} (n ${box.n})`;

function launchCompositionText({ launches, chars, share: shares }: LaunchComposition): string {
  const partTexts = CONTEXT_PART_KINDS.map((part) => `${part} ${kiloTokens(chars[part])} chars ${share(shares[part])}`);
  return `${launches} ${launches === 1 ? "launch" : "launches"}: ${partTexts.join(", ")}`;
}

/** Context cost per role: tokens summed and median per agent, cache share, and the launch context by part. */
function contextLines(context: Partial<Record<string, RoleContext>>): string[] {
  const tokensText = ({ uncached, cacheRead, output }: RoleContext["tokens"]): string => `uncached ${kiloTokens(uncached)}, cache read ${kiloTokens(cacheRead)}, output ${kiloTokens(output)}`;
  const lines = Object.entries(context).map(([role, roleContext]) => {
    const { tokens, medianPerAgent, cacheShare, launch } = roleContext!;
    const median = medianPerAgent === null ? "?" : tokensText(medianPerAgent);
    const launchText = launch === null ? `launch ${PREDATES_RUN_FACTS}` : launchCompositionText(launch);
    return `${role}: ${tokensText(tokens)}, cache ${share(cacheShare)}; median per agent ${median}; ${launchText}`;
  });
  return lines.length === 0 ? [] : ["Context per role:", ...lines];
}

function breakdownText({ wallMs, parts }: RuntimeBreakdown): string {
  const partTexts = RUNTIME_PARTS.map((part) => `${part} ${duration(parts[part].ms)} ${share(parts[part].share)}`);
  return `wall ${duration(wallMs)}: ${partTexts.join(", ")}`;
}

/** Runtime: the parts of the summed wall time with its gates and slowest gate steps, then each wave's parts. */
function runtimeLines(runtime: RuntimeInsight): string[] {
  const { total } = runtime;
  const waveLines = runtime.waves.map(({ tag, breakdown }) => `  ${tag}: ${breakdown === null ? PREDATES_RUN_FACTS : breakdownText(breakdown)}`);
  if (total === null) return [`Runtime: ${PREDATES_RUN_FACTS}`, ...waveLines];
  const gateTexts = Object.entries(total.gates).map(([kind, gate]) => `${kind} ${plural(gate!.runs, "run")}${gate!.failed > 0 ? ` (${gate!.failed} failed)` : ""} queued ${duration(gate!.queueMs)} ran ${duration(gate!.runMs)}`);
  const stepTexts = total.steps.slice(0, SHOWN_ITEMS).map(({ name, runs, ms }) => `${name} ${plural(runs, "run")} ${duration(ms)}`);
  return [
    `Runtime: ${breakdownText(total)}`,
    ...(gateTexts.length === 0 ? [] : [`Gates (overlapping, summed): ${gateTexts.join(", ")}`]),
    ...(stepTexts.length === 0 ? [] : [`Slowest gate steps: ${[...stepTexts, ...moreThanShown(total.steps.length)].join(", ")}`]),
    "By wave:",
    ...waveLines,
  ];
}

/** Per role: the tools with the largest share of its tool input, an estimate from characters. */
function toolInputLines(toolInput: Partial<Record<string, ToolInputShare[]>>): string[] {
  const lines = Object.entries(toolInput).map(([role, shares]) => {
    const shown = shares!.slice(0, SHOWN_ITEMS).map(({ tool, inTokens, share: fraction }) => `${tool} ${kiloTokens(inTokens)} ${share(fraction)}`);
    return `${role}: ${[...shown, ...moreThanShown(shares!.length)].join(", ")}`;
  });
  return lines.length === 0 ? [] : [`Tool input per role (estimated: characters / ${CHARS_PER_TOKEN}):`, ...lines];
}

/** Orchestration overhead: cost and output of orchestrators, architects and scouts, and each wave's time to its first task. */
function overheadLines({ cost, costShare, output, outputShare, firstTask }: OrchestrationOverhead): string[] {
  const waveTexts = firstTask.waves.map(({ tag, ms }) => `${tag} ${knownDuration(ms)}`);
  return [
    `Orchestration (orchestrator, architect, scout): ${dollars(cost)} ${share(costShare)} of cost, output ${output} ${share(outputShare)} of output`,
    `  first task after: median ${knownDuration(firstTask.median)}${waveTexts.length === 0 ? "" : `; ${waveTexts.join(", ")}`}`,
  ];
}

/** Effective parallelism per wave (agent time over wall time) and its five numbers. */
function parallelismLines({ waves, box }: ParallelismInsight): string[] {
  if (waves.length === 0) return [];
  const waveLines = waves.map(
    ({ tag, agentMs, wallMs, effective, codersAverage, codersPeak }) =>
      `  ${tag}: ${ratio(effective)}x (agents ${knownDuration(agentMs)}, wall ${duration(wallMs)}), coders average ${ratio(codersAverage)}, peak ${codersPeak ?? "?"}`,
  );
  return [`Parallelism (agent time / wall time): ${box === null ? "?" : fiveNumbersText(box, ratio)}`, ...waveLines];
}

/** The tools with most failed calls, by role. */
function failureLines(failures: readonly ToolFailures[] | null): string[] {
  if (failures === null) return ["Failed tool calls: unknown: no tool-failure log covers the scope, or its wave predates the run facts"];
  if (failures.length === 0) return ["Failed tool calls: none"];
  const lines = failures.slice(0, SHOWN_ITEMS).map(({ tool, failures: count, byRole }) => toolCountLine(tool, count, byRole));
  return ["Failed tool calls:", ...lines, ...moreThanShown(failures.length).map((more) => `  ${more}`)];
}

function toolCountLine(tool: string, count: number, byRole: Partial<Record<string, number>>): string {
  const roleTexts = Object.entries(byRole).map(([role, roleCount]) => `${role} ${roleCount}`);
  return `  ${tool}: ${count} (${roleTexts.join(", ")})`;
}

/** The tools with most probes (failed results that only probed, no failures), by role; nothing without any. */
function probeLines(probes: readonly ToolProbes[] | null): string[] {
  if (probes === null || probes.length === 0) return [];
  const lines = probes.slice(0, SHOWN_ITEMS).map(({ tool, probes: count, byRole }) => toolCountLine(tool, count, byRole));
  return ["Probes (a grep without a match, a missing path; no failures):", ...lines, ...moreThanShown(probes.length).map((more) => `  ${more}`)];
}

/** Per role: the share of its wall time spent waiting, and its rows that waited the largest share. */
function waitingLines(waiting: Partial<Record<string, RoleWaiting>>): string[] {
  const lines = Object.entries(waiting).flatMap(([role, roleWaiting]) => {
    const { waitingMs, wallMs, share: fraction, top } = roleWaiting!;
    const topLines = top.map(({ agent, name, tag, waitingMs: agentWaitingMs, share: agentShare }) => `  ${agent} ${name} (${tag}) ${duration(agentWaitingMs)} ${share(agentShare)}`);
    return [`${role}: ${duration(waitingMs)} of ${duration(wallMs)} wall ${share(fraction)}`, ...topLines];
  });
  return lines.length === 0 ? [] : ["Waiting per role:", ...lines];
}

/** `duration`, in seconds below a minute: most waits for a folder are that short. */
const waitDuration = (ms: number): string => (ms < 60_000 ? `${Math.round(ms / 1000)}s` : duration(ms));

/** Per role: how long its launches waited for their folder and, for a reading role, whether the cap on reading folders was reached. */
function folderWaitLines(folderWaits: FolderWaits): string[] {
  const lines = Object.entries(folderWaits).map(([role, { waits, totalMs, medianMs, longestMs, peakInUse, cap }]) => {
    const waitText = `${role}: ${plural(waits, "wait")}, total ${waitDuration(totalMs)}, median ${waitDuration(medianMs)}, longest ${waitDuration(longestMs)}`;
    if (peakInUse === null || cap === null) return waitText;
    return `${waitText}; at most ${peakInUse} of ${cap} reading folders in use, cap ${peakInUse >= cap ? "reached" : "not reached"}`;
  });
  return lines.length === 0 ? [] : ["Waits for a folder per role:", ...lines];
}

/** Provider events: counts by kind, incidents by provider, then the latest events. */
function errorLines(errors: ErrorLog | null): string[] {
  if (errors === null) return [`Provider errors: ${PREDATES_RUN_FACTS}`];
  const { rows, byKind, incidents, byProvider } = errors;
  if (rows.length === 0) return ["Provider errors: none"];
  const kindTexts = Object.entries(byKind).map(([kind, count]) => `${kind} ${count}`);
  const providerTexts = Object.entries(byProvider).map(([provider, count]) => `${provider} ${count}`);
  const latest = rows.slice(-SHOWN_ERRORS).map(
    ({ at, agent, kind, provider, model, latencyMs, message }) =>
      `  ${at} ${agent} ${kind} ${provider ?? "?"}/${model ?? "?"}${latencyMs === null ? "" : ` after ${Math.round(latencyMs / 1000)}s`}: ${oneLine(message)}`,
  );
  return [
    `Provider errors: ${plural(rows.length, "event")} (${kindTexts.join(", ")}), ${plural(incidents, "incident")}${providerTexts.length === 0 ? "" : ` (${providerTexts.join(", ")})`}`,
    ...(rows.length > SHOWN_ERRORS ? [`  latest ${SHOWN_ERRORS}:`] : []),
    ...latest,
  ];
}

/** Each specification's inputs against its outcome; nothing in a wave scope. */
function specificationOutcomeLines(specifications: readonly SpecificationOutcome[] | null): string[] {
  if (specifications === null || specifications.length === 0) return [];
  const lines = specifications.map(({ plan, id, inputs, waves, tasks, rounds, cost, durationMs }) => {
    const outcome = `${plural(waves, "wave")}, ${plural(tasks, "task")}, ${plural(rounds, "round")}, ${dollars(cost)}, ${durationMs === null ? "running" : duration(durationMs)}`;
    if (inputs === null) return `${plan} ${id}: inputs unknown: none recorded for its plan -> ${outcome}`;
    const { requirements, textChars, estimate, repo } = inputs;
    const { unexplored, stale, check, current } = repo.map;
    const map = `map ${current} current, ${check} check, ${stale} stale, ${unexplored} unexplored`;
    return `${plan} ${id}: ${plural(requirements, "requirement")}, ${textChars} chars, estimate ${estimate ?? "?"}, repo ${plural(repo.sourceFiles, "source file")} ${kiloTokens(repo.sourceChars)} chars, ${map} -> ${outcome}`;
  });
  return ["Specifications (inputs -> outcome):", ...lines];
}

const SHOWN_DIGITS = 3;
const MS_PER_SECOND = 1000;
/** By digits, not decimals: a small figure (one run a week, a share of 0.2%) must not read as 0. */
const figure = (value: number): string => String(Number(value.toPrecision(SHOWN_DIGITS)));
const seconds = (ms: number | null): string => orUnknown(ms, (known) => `${figure(known / MS_PER_SECOND)}s`);
const gibibytes = (bytes: number | null): string => orUnknown(bytes, (known) => `${figure(known / BYTES_PER_GIB)} GiB`);
const stalledShare = (fraction: number | null): string => orUnknown(fraction, (known) => `${figure(known * PERCENT)}%`);
const rate = (value: number | null): string => orUnknown(value, figure);
const spreadText = ({ median, p95 }: Spread, shown: (value: number | null) => string): string => (median === null ? "unknown" : `${shown(median)} / ${shown(p95)}`);
const cpuText = (userMs: number | null, systemMs: number | null): string => `CPU user ${seconds(userMs)}, system ${seconds(systemMs)}`;
const peaksText = (memoryBytes: number | null, processes: number | null): string => `peak memory ${gibibytes(memoryBytes)}, peak processes ${orUnknown(processes, String)}`;

/** Per machine of the window: its costliest commands, usage per role, stalled shares and the sampler's own CPU time. */
function machineLines({ from, to, machines }: Insights["machine"]): string[] {
  const span = `${from} to ${to}`;
  // Facts without a machine name predate the machine facts: only they are no figures.
  const hasMachineFacts = machines.some(({ machine }) => machine !== null);
  if (!hasMachineFacts) return [`Machine figures, ${span}: unknown: no machine facts recorded`];
  return machines.flatMap((machine) => [`Machine ${machine.machine ?? "unknown"}, ${span}:`, ...machineFigureLines(machine).map((line) => `  ${line}`)]);
}

function machineFigureLines({ commands, roles, stalled, pressure, samples, recorderCpuMs }: MachineInsight): string[] {
  const roleLines = Object.entries(roles).map(([role, usage]) => `  ${role}: ${agentUsageText(usage!)}`);
  const availableBytes = pressure.flatMap(({ memoryAvailableBytes }) => memoryAvailableBytes ?? []);
  const lowestAvailable = availableBytes.length === 0 ? null : Math.min(...availableBytes);
  return [
    ...(commands.length === 0 ? ["Commands: none measured"] : ["Commands by CPU time (cores used, core wait: median / 95th percentile):"]),
    ...commands.slice(0, SHOWN_ITEMS).map((command) => `  ${commandText(command)}`),
    ...moreThanShown(commands.length).map((more) => `  ${more}`),
    ...(roleLines.length === 0 ? [] : ["Agents by role:", ...roleLines]),
    `Stalled for a core: machine ${stalledShare(stalled.cpu)}, heavy commands ${stalledShare(stalled.heavyCpu)}, agents ${stalledShare(stalled.agentsCpu)}; for memory: ${stalledShare(stalled.memory)}, lowest available ${gibibytes(lowestAvailable)} (${plural(samples, "sample")})`,
    `Sampler's own CPU: ${seconds(recorderCpuMs)}`,
  ];
}

function commandText({ use, command, runs, unmeasured, runsPerHour, cpuUserMs, cpuSystemMs, coresUsed, coreWaitMs, memoryPeakBytes, pidsPeak }: CommandInsight): string {
  const runsText = `${plural(runs, "run")}${unmeasuredText(unmeasured)}, ${rate(runsPerHour)}/h`;
  const coresText = `cores used ${spreadText(coresUsed, rate)}, core wait ${spreadText(coreWaitMs, seconds)}`;
  return `${use ?? "unknown use"} ${oneLine(command)}: ${runsText}, ${cpuText(cpuUserMs, cpuSystemMs)}, ${coresText}, ${peaksText(memoryPeakBytes, pidsPeak)}`;
}

function agentUsageText({ count, unmeasured, usage }: UsageSum): string {
  const launches = `${count} ${count === 1 ? "launch" : "launches"}${unmeasuredText(unmeasured)}`;
  return `${launches}, ${cpuText(usage.cpuUserMs, usage.cpuSystemMs)}, stalled for a core ${seconds(usage.cpuStalledMs)}, ${peaksText(usage.memoryPeakBytes, usage.pidsPeak)}`;
}

/** The tasks whose discarded rounds cost most (an unknown cost last), with where their time went. */
function discardedWorkLines({ taskTimes, runtime }: Insights): string[] {
  if (taskTimes.length === 0) return [];
  const tagByWave = new Map(runtime.waves.map(({ wave, tag }) => [wave, tag]));
  const unknownCount = taskTimes.filter(({ rounds }) => rounds.length === 0).length;
  const unknownText = unknownCount === 0 ? "" : ` (${plural(unknownCount, "task")} unknown)`;
  const discarding = taskTimes.filter(({ discarded }) => discarded.rounds > 0);
  if (discarding.length === 0) return [`Discarded work: ${unknownCount === taskTimes.length ? "unknown" : `none${unknownText}`}`];
  const costliest = discarding.toSorted(({ discarded: first }, { discarded: second }) => (second.cost ?? -1) - (first.cost ?? -1) || second.rounds - first.rounds);
  return [
    `Tasks with the most discarded work${unknownText}:`,
    ...costliest.slice(0, SHOWN_ITEMS).map((task) => `  ${tagByWave.get(task.wave)} ${taskTimeText(task)}`),
    ...moreThanShown(costliest.length).map((more) => `  ${more}`),
  ];
}

function taskTimeText({ key, rounds, discarded, queuedMs, modelMs, toolsMs, testsMs, reviewMs }: TaskTime): string {
  const time = (ms: number | null) => orUnknown(ms, duration);
  const discardedText = `cost ${orUnknown(discarded.cost, dollars)}, agent CPU ${seconds(discarded.agentCpuMs)}, commands CPU ${seconds(discarded.commandCpuMs)}`;
  const split = `queued ${time(queuedMs)}, model ${time(modelMs)}, tools ${time(toolsMs)}, tests ${time(testsMs)}, review ${time(reviewMs)}`;
  return `${key}: ${discarded.rounds} of ${plural(rounds.length, "round")} discarded: ${discardedText}; time: ${split}`;
}
