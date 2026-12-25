/**
 * A task for its reader, as markdown: its brief, its final message once it is finished, then what was said to and by
 * its coder in order. Consumes a `TaskView` and its timeline (`tasks.timeline`), provides `taskDetail`. Pure: no I/O.
 * The text below the titles is `detail-text.ts`'s, which gigachad-bot shows too.
 *
 * - Facts line: state, round, cost, the tests its latest gate selected, tag
 * - `name`: the name of the row that opened it, in full, first on the facts line (a grid cuts long names)
 * - A wave's orchestrator (`orchestratorDetail`, an `OrchestratorView`): the contracts it wrote, the tasks it wrote,
 *   its questions with their answers, each in order of writing
 * - A wave's reviewer (`reviewerDetail`): its task reviews and the wave's own passes, oldest first;
 *   its cost the review records' (`cost` of metrics.ts), which sum to its session's
 * - A plan's architect (`architectDetail`, its log): its turns, the last done turn's decisions and per specification its contracts
 */
import type { TaskView, TimelineEntry } from "../task/task-views.ts";
import type { AgentLaunch, OrchestratorView, WaveView } from "../answers.ts";
import type { ArchitectEvent } from "../plan/architect.ts";
import type { WaveTaskReview } from "../wave/wave-record.ts";
import { isFinal } from "../task/state.ts";
import { selectionText } from "../task/gates.ts";
import { dollars, kiloTokens } from "../base/util.ts";
import { cost } from "../agents/metrics.ts";
import { clock, orchestratorText, reviewsText, section, taskText } from "../detail-text.ts";

export function taskDetail(view: TaskView, entries: readonly TimelineEntry[], name?: string): string {
  const state = view.interrupted ? "interrupted" : (view.state ?? "starting").replace(/_/g, " ");
  const facts = [...(name === undefined ? [] : [name]), state, ...(view.round ? [`round ${view.round}`] : []), ...(view.usage ? [dollars(view.usage.cost)] : []), ...(view.testSelection ? [`tests ${selectionText(view.testSelection)}`] : []), view.tag];
  const finalMessage = view.state !== null && isFinal(view.state) ? view.lastMessage : null;
  const text = taskText({ entries, role: view.role, finalMessage, openQuestion: view.question });
  return [`# ${view.title}`, facts.join(" · "), text].join("\n\n");
}

/** A recorded launch as facts: tier, model, thinking when passed. */
function launchFacts(agent: AgentLaunch | null): string[] {
  if (agent === null) return [];
  return [agent.tier, agent.model, ...(agent.thinking === null ? [] : [`thinking ${agent.thinking}`])];
}

export function orchestratorDetail(view: OrchestratorView): string {
  return [
    `# Orchestrator of wave ${view.tag}`,
    [...launchFacts(view.agent), ...(view.usage ? [dollars(view.usage.cost), `${kiloTokens(view.usage.output)} out`] : [])].join(" · "),
    orchestratorText(view),
  ].join("\n\n");
}

export function reviewerDetail(wave: Pick<WaveView, "tag" | "reviews"> & { taskReviews: readonly WaveTaskReview[] }): string {
  const all = [...wave.taskReviews, ...wave.reviews];
  return [
    `# Reviewer of wave ${wave.tag}`,
    `${all.length} reviews · ${dollars(cost(all))}`,
    reviewsText(wave.taskReviews, wave.reviews),
  ].join("\n\n");
}

export function architectDetail(store: string, events: readonly ArchitectEvent[]): string {
  const heading = `# Architect of ${store}`;
  const starts = events.flatMap((event) => (event.kind === "turn" ? [event] : []));
  if (starts.length === 0) return [heading, "_no turn yet_"].join("\n\n");
  const ends = events.flatMap((event) => (event.kind === "end" ? [event] : []));
  const turnLines = starts.map((start) => {
    const end = ends.find((event) => event.id === start.id);
    const outcome = end === undefined ? "not ended" : end.state === "failed" ? `failed: ${end.error}` : "done";
    return `- ${clock(start.at)} ${outcome}`;
  });
  const lastDone = ends.findLast((event) => event.state === "done");
  if (lastDone === undefined || lastDone.state !== "done") return [heading, section("Turns", turnLines)].join("\n\n");
  const decisions = lastDone.decisions.map(({ decision, reason }) => `- ${decision}: ${reason}`);
  const specifications = lastDone.specifications.map(({ specification, provides, consumes }) => `- ${specification}: provides ${provides.join(", ") || "none"} · consumes ${consumes.join(", ") || "none"}`);
  return [heading, section("Turns", turnLines), section("Decisions", decisions), section("Contracts per specification", specifications)].join("\n\n");
}
