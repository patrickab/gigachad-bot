/**
 * The declarations of the retired `factory_ask_supervisor` and `factory_note`, which only coder and documenter threads
 * of an older release are granted; the others write to their partner with `factory_message` (`agents/message-host.ts`).
 * `actions/agent-tools.ts` runs them; the check of a call is `tool-outbox.ts`'s.
 */
import { obj, oneOf, opt, str } from "harness-bridge/schema";
import { DECISION_ASK_PARAMS } from "../base/decision-ask.ts";

export const CODER_ASK_SPEC = {
  name: "factory_ask_supervisor",
  label: "Ask the supervisor",
  description: [
    "Ask whoever runs this factory task a question you cannot answer from the request or the code (a decision, missing information).",
    "- End your turn right after the call: the answer arrives as the next message and you continue the same round; the factory commits your worktree meanwhile",
    "- Refused next to another tool call in the same message, while a message is queued for you, and outside a running task",
    "- A decision: fill `problem`, `implications` and `options` (each with its implications, exactly one `recommended`), and `default` when an option is safe to take unanswered",
    "- `question` alone: a free-text ask",
  ].join("\n"),
  promptSnippet: "Ask the task's supervisor a blocking question, then end the turn; the answer comes as the next message",
  parameters: obj({
    question: str({ description: "The question, self-contained: the supervisor has not seen your work; one line in a structured ask" }),
    ...DECISION_ASK_PARAMS,
  }),
};

export const ASK_RECORDED_ANSWER = "Question recorded. End your turn now, with no further tool call: the answer arrives as the next message.";

export const NOTE_TOOL = {
  name: "factory_note",
  label: "Note",
  description: [
    "Leave a note; your turn goes on. By kind:",
    "- \"handover\": a point of your task for the wave's task `task` (its key); it goes to your partner, the wave's orchestrator or supervisor, who passes on what that task needs; refused for a task in no wave",
    "- \"contract_change\": a contract change you request, with its exact shape",
    "- \"risk\": an open risk",
    "- \"left\": a point your request lists by its id in brackets (`point`) that you do not fix, with why in `text`",
    "Contract changes and risks reach the supervisor with the wave's report.",
  ].join("\n"),
  promptSnippet: "Hand your partner a point for another task of the wave, request a contract change or name a risk",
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

/** The answer to a handover for the wave's task `receiver`. */
export const handedOverAnswer = (receiver: string): string => `Your partner gets it and passes on what task ${receiver} needs.`;
