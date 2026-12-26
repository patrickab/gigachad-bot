/**
 * The declarations of the retired `factory_ask_supervisor` and `factory_note`, which only coder and documenter threads
 * of an older release are granted; the others write to their partner with `factory_message` (`agents/message-host.ts`). What Pi's registration (`pi/task-session.ts`)
 * and the thread's tool table (`actions/agent-tools.ts`) share. The check of a call is `tool-outbox.ts`'s.
 * - A host differs only in how the turn ends after an ask (`AskTurnEnd`): Pi's call terminates the run, a thread's coder
 *   is told to end it
 */
import { obj, oneOf, opt, str } from "harness-bridge/schema";
import { DECISION_ASK_PARAMS } from "../base/decision-ask.ts";

/** How a host's ask ends the turn, in the words of the tool's description, prompt snippet and answer. */
export interface AskTurnEnd {
  rule: string;
  snippet: string;
  instruction: string;
}

export const askSupervisorTool = (turnEnd: AskTurnEnd) => ({
  name: "factory_ask_supervisor",
  label: "Ask the supervisor",
  description: [
    "Ask whoever runs this factory task a question you cannot answer from the request or the code (a decision, missing information).",
    `- ${turnEnd.rule}: the answer arrives as the next message and you continue the same round; the factory commits your worktree meanwhile`,
    "- Refused next to another tool call in the same message, while a message is queued for you, and outside a running task",
    "- A decision: fill `problem`, `implications` and `options` (each with its implications, exactly one `recommended`), and `default` when an option is safe to take unanswered",
    "- `question` alone: a free-text ask",
  ].join("\n"),
  promptSnippet: `Ask the task's supervisor a blocking question${turnEnd.snippet}`,
  parameters: obj({
    question: str({ description: "The question, self-contained: the supervisor has not seen your work; one line in a structured ask" }),
    ...DECISION_ASK_PARAMS,
  }),
});

export const askRecordedAnswer = ({ instruction }: AskTurnEnd): string => `Question recorded. ${instruction}: the answer arrives as the next message.`;

export const NOTE_TOOL = {
  name: "factory_note",
  label: "Note",
  description: [
    "Leave a note; your turn goes on. By kind:",
    "- \"handover\": a point of your task for the wave's task `task` (its key); it reaches that task whatever its state; refused for a task in no wave",
    "- \"contract_change\": a contract change you request, with its exact shape",
    "- \"risk\": an open risk",
    "- \"left\": a point your request lists by its id in brackets (`point`) that you do not fix, with why in `text`",
    "Contract changes and risks reach the supervisor with the wave's report.",
  ].join("\n"),
  promptSnippet: "Hand a point to another task of the wave, request a contract change or name a risk",
  parameters: obj({
    kind: oneOf(["handover", "contract_change", "risk", "left"], { description: "What the note is; see the tool description" }),
    text: str({ description: "The note, self-contained: its reader has not seen your work" }),
    task: opt(str({ description: "handover only, required there: the key of the wave's task it goes to" })),
    point: opt(str({ description: "left only, required there: the id in brackets of the listed point you do not fix, without the brackets" })),
  }),
};

/** The answer to a recorded note; `point`: the listed point a `left` note keeps open. */
export const notedAnswer = (point: string | undefined): string =>
  point === undefined ? "Noted: the supervisor gets it with the wave's report." : `Noted: point ${point} stays open with your reason.`;

/** The answer to a made handover; `receipt`: what `handOver` answered. */
export const handedOverAnswer = (receipt: string): string => `Handed over: ${receipt}.`;
