/**
 * `agent-factory/detail-text`: the markdown a person reads about a task's messages, a wave's orchestrator, its
 * reviews and a plan's stage, shared by the factory's own views and gigachad-bot's frontend (contract
 * `factory-answers-copy`). Pure: no I/O.
 * - Published like `answers.ts` and copied into the frontend: it imports only that (`answers.test.ts`)
 * - Page titles, facts lines and cost formats are the caller's
 */
import type { AnsweredFinding, OrchestratorView, PlanStageFields, TaskRole, TimelineKind, UiCheck, WaveReview } from "./answers.ts";

/** Lines of a failed gate's output shown. */
const GATE_TAIL_LINES = 15;

/** ` · HH:MM` of an ISO time in local time, "" when it does not parse. */
export function clock(at: string): string {
  const time = new Date(at);
  return Number.isNaN(time.getTime()) ? "" : ` · ${String(time.getHours()).padStart(2, "0")}:${String(time.getMinutes()).padStart(2, "0")}`;
}

export function section(title: string, items: readonly string[], separator = "\n\n"): string {
  return `## ${title}\n\n${items.length > 0 ? items.join(separator) : "_none_"}`;
}

/** A finding as a list item, the further lines of its text within it. */
function findingLine(finding: AnsweredFinding): string {
  return `- ${finding.severity} \`${finding.file}${finding.line === null ? "" : `:${finding.line}`}\` ${finding.text.replace(/\n(?=[^\n])/g, "\n  ")}`;
}

function uiCheckLine(check: UiCheck): string {
  const screenshot = check.screenshot === undefined ? "" : ` · screenshot \`${check.screenshot}\``;
  const detail = check.detail === undefined ? "" : `: ${check.detail}`;
  return `- UI ${check.result} ${check.check}${screenshot}${detail}`;
}

/** A review: its heading, its findings, its interface checks. */
function reviewText(review: WaveReview, headingPrefix: string): string {
  const findings = review.findings.map(findingLine);
  const uiChecks = (review.uiChecks ?? []).map(uiCheckLine);
  const lists = [findings, uiChecks].filter((lines) => lines.length > 0).map((lines) => lines.join("\n"));
  return [`**${headingPrefix}round ${review.round} · ${review.verdict}**${clock(review.at)}`, ...lists].join("\n\n");
}

/** A wave's task reviews, then its own passes, each in the given order. */
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string {
  return [
    section("Task reviews", taskReviews.map((review) => reviewText(review, `${review.key} · `))),
    section("Wave reviews", waveReviews.map((review) => reviewText(review, ""))),
  ].join("\n\n");
}

/** The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. */
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string {
  return [
    section("Contracts", contracts.map(({ name, op }) => `**${name}**\n\n\`\`\`json\n${JSON.stringify(op, null, 2)}\n\`\`\``)),
    section("Tasks", tasks.map(({ key, title }) => `- **${key}** ${title}`), "\n"),
    section("Questions", questions.map(({ task, question, answer }) => `**← task ${task} asks**\n\n${question.trim()}\n\n**→ answer**\n\n${answer.trim() || "_none yet_"}`)),
  ].join("\n\n");
}

/** The plan's stage in one line. */
export function planStageText({ stage, landed, landingFailure }: Pick<PlanStageFields, "stage" | "landed" | "landingFailure">): string {
  if (stage === "landed" && landed !== null) return `landed ${landed.commit.slice(0, 8)} on ${landed.target}`;
  if (stage === "landing_failed" && landingFailure !== null) return `landing failed: ${landingFailure.reason}`;
  return "open";
}

/** A timeline entry as these texts read it: its data may be an older factory's, so each field is looked up. */
type ShownEntry = { at: string; kind: TimelineKind; data: object };

function field<T>(data: object, key: string): T | undefined {
  return (data as Record<string, T | undefined>)[key];
}

/** One block of a task's messages section: heading line, then text; `round` 0 before its first round. */
export type MessageBlock = { kind: TimelineKind; round: number; text: string };

/** What was said to and by a task's agent, each failed gate and each rejecting review, oldest first. */
export function messageBlocks(entries: readonly ShownEntry[], role: TaskRole): MessageBlock[] {
  const blocks: MessageBlock[] = [];
  let round = 0;
  const block = (entry: ShownEntry, who: string, text: string) => blocks.push({ kind: entry.kind, round, text: `**${who}**${clock(entry.at)}\n\n${text.trim()}` });
  let users = 0;
  entries.forEach((entry, index) => {
    if (entry.kind === "round") round = field<number>(entry.data, "round") ?? round;
    const text = field<string>(entry.data, "text") ?? "";
    if (entry.kind === "user") {
      // the first one is the request: the brief
      if (users++ > 0) block(entry, `→ to the ${role}`, text);
    } else if (entry.kind === "question") {
      block(entry, `← the ${role} asks`, text);
    } else if (entry.kind === "coder") {
      // what ended a turn: the last of the coder's messages in a row
      if (entries[index + 1]?.kind !== "coder") block(entry, `← from the ${role}`, text);
    } else if (entry.kind === "gate" && field<number | null>(entry.data, "exitCode") !== 0) {
      const tail = (field<string>(entry.data, "outputTail") ?? "").trimEnd().split("\n").slice(-GATE_TAIL_LINES).join("\n");
      block(entry, `→ gate failed: \`${(field<string[]>(entry.data, "argv") ?? []).join(" ")}\``, `\`\`\`\n${tail}\n\`\`\``);
    } else if (entry.kind === "review" && field<boolean>(entry.data, "approved") === false) {
      const findings = field<AnsweredFinding[]>(entry.data, "findings") ?? [];
      block(entry, "→ review rejected", findings.map(findingLine).join("\n"));
    }
  });
  return blocks;
}

/** The request a task's agent started with. */
export function briefText(entries: readonly ShownEntry[]): string {
  const request = entries.find((entry) => entry.kind === "task");
  return (request && field<string>(request.data, "request")) || "_not recorded yet_";
}

/**
 * A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message
 * to it but the request (`→`), its questions and the message that ended each of its turns (`←`), each failed gate and
 * each rejecting review (`→`).
 */
export function taskText(task: {
  entries: readonly ShownEntry[];
  role: TaskRole;
  /** Null while the task is unfinished. */
  finalMessage: string | null;
  openQuestion: string | null;
}): string {
  return [
    "## Brief",
    briefText(task.entries),
    ...(task.finalMessage ? ["## Final message", task.finalMessage] : []),
    ...(task.openQuestion ? ["## Open question", task.openQuestion] : []),
    section("Messages", messageBlocks(task.entries, task.role).map((block) => block.text), "\n\n---\n\n"),
  ].join("\n\n");
}
