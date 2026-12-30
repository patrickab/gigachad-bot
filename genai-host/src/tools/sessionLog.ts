// The `session_log` tool: the agent reports where its session's task stands, for the briefing above its chat.
import { answerUnlessRefused, refusal, type AppThreadTool, type ToolFactory } from "./deps.ts";
import { threadPath } from "./backend.ts";
import { asRecord } from "../json.ts";

const MAX_STATUS_LENGTH = 120;
const MIN_OPTIONS = 2;
const DECISION_FIELDS = ["code", "question", "background"] as const;

const text = (value: unknown): string => (typeof value === "string" ? value.trim() : "");
/** One plain line: the briefing shows it without Markdown, and the backend finds an answer by the line it stands on. */
const line = (value: unknown): string => text(value).replaceAll("`", "").replace(/\s+/g, " ");

type Decision = Record<(typeof DECISION_FIELDS)[number] | "recommendation" | "about", string> & { options: string[] };

function decisionOf(input: unknown): Decision {
  const { code, question, background, options, recommendation, about } = asRecord(input);
  return {
    code: line(code),
    question: line(question),
    background: text(background),
    options: Array.isArray(options) ? options.map(line).filter(Boolean) : [],
    recommendation: text(recommendation),
    about: text(about),
  };
}

function settledOf(input: unknown): { code: string; answer: string } {
  const { code, answer } = asRecord(input);
  return { code: line(code), answer: text(answer) };
}

export const sessionLogTools: ToolFactory = (deps) => {
  // A terminal shows no briefing: its reply has to hold everything
  const tool: AppThreadTool = {
    isForAppThreadsOnly: true,
    name: "session_log",
    description:
      "Report where the task of this session stands. The user follows many sessions through these reports instead of reading the chats: " +
      "the newest one heads the briefing above the chat, together with the open decisions; each `done` stays in the session's log. " +
      "You must call it once, right before the reply that ends a turn, whenever the user gave you something to do or the turn changed, built, ran or measured something, " +
      "however small, also when nothing had to be changed or you are blocked; never after a turn that only answered or discussed. Merges and landed waves are added by themselves: do not log them. " +
      "Then keep the reply short and do not repeat the report in it.",
    inputSchema: {
      type: "object",
      properties: {
        status: { type: "string", description: `The bottom line in one plain sentence, at most ${MAX_STATUS_LENGTH} characters: what is true now that matters to the user, not what you did, e.g. "Test runs take 127 s instead of 204 s". Leave open decisions out, they show below it` },
        done: {
          type: "string",
          description:
            "Markdown, 1 to 5 short bullets: what changed or was measured since the last report, with before and after, for someone who looks back " +
            "in weeks. Link what matters (pull request, page). Omit when nothing got done",
        },
        decisions: {
          type: "array",
          description:
            "Decisions that wait for the user and are new, or whose text you improve. Those of earlier reports stay open by themselves until they are answered: do not repeat them",
          items: {
            type: "object",
            properties: {
              code: { type: "string", description: "Its reference point in the chat, e.g. D4, or Q2 for an open question. Never reuse a code for another question" },
              question: { type: "string", description: "What has to be decided or answered, in one short plain sentence" },
              background: { type: "string", description: "Markdown in the form that serves this decision best (prose, bullets, a small table, a diagram): what the user has to know to decide without opening the chat. Do not hint at your recommendation" },
              options: {
                type: "array",
                items: { type: "string" },
                minItems: MIN_OPTIONS,
                description: "The real alternatives, each a short plain phrase that says what happens; shown as O1, O2, ... in this order. Omit for a question the user answers in their own words",
              },
              recommendation: { type: "string", description: "Markdown: which option you recommend and why, naming what speaks against it. Folded away until the user opens it, so that it does not bias them. Omit when you have no clear one" },
              about: { type: "string", description: "The id of the factory record it belongs to, e.g. plan-3 or question-7 of your brainstorm; the briefing links it" },
            },
            required: [...DECISION_FIELDS],
            additionalProperties: false,
          },
        },
        settled: {
          type: "array",
          description: "Open decisions that no longer wait: the user decided them in the chat in their own words, or they became moot. Answers picked in the briefing are settled already",
          items: {
            type: "object",
            properties: {
              code: { type: "string" },
              answer: { type: "string", description: "What the user decided, or why it is moot, in a few words" },
            },
            required: ["code", "answer"],
            additionalProperties: false,
          },
        },
      },
      required: ["status"],
      additionalProperties: false,
    },
    async call(input, { session }) {
      const status = line(input.status);
      if (!status || status.length > MAX_STATUS_LENGTH) return refusal(`Pass \`status\` as one sentence of at most ${MAX_STATUS_LENGTH} characters.`);
      const decisions = Array.isArray(input.decisions) ? input.decisions.map(decisionOf) : [];
      const settled = Array.isArray(input.settled) ? input.settled.map(settledOf) : [];
      const isIncomplete = decisions.some((decision) => DECISION_FIELDS.some((field) => decision[field] === ""));
      if (isIncomplete) return refusal("Give every decision a `code`, a `question` and its `background`.");
      const hasSingleOption = decisions.some(({ options }) => options.length > 0 && options.length < MIN_OPTIONS);
      if (hasSingleOption) return refusal(`Give at least ${MIN_OPTIONS} \`options\`, or none for an open question.`);
      if (settled.some(({ code, answer }) => !code || !answer)) return refusal("Give everything `settled` its `code` and `answer`.");
      return answerUnlessRefused(async () => {
        await deps.requestBackend("POST", threadPath(session, "log"), { body: { status, done: text(input.done), decisions, settled } });
        return "Logged.";
      });
    },
  };
  return [tool];
};
