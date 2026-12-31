// The `session_log` tool: the agent reports the checkpoints of its session, for its log and the cards at the end of its chat.
import { answerUnlessRefused, refusal, type AppThreadTool, type ToolFactory } from "./deps.ts";
import { threadPath } from "./backend.ts";
import { asRecord } from "../json.ts";

const DECISION_FIELDS = ["code", "question"] as const;

const text = (value: unknown): string => (typeof value === "string" ? value.trim() : "");
/** One plain line: the briefing shows it without Markdown, and the backend finds an answer by the line it stands on. */
const line = (value: unknown): string => text(value).replaceAll("`", "").replace(/\s+/g, " ");

/** The bullets of a list, also of one written as a Markdown text, each on one line without its marker. */
function bulletsOf(value: unknown): string[] {
  const lines = Array.isArray(value) ? value : text(value).split("\n");
  return lines.map((bullet) => text(bullet).replace(/\s+/g, " ").replace(/^[-*] /, "")).filter(Boolean);
}

interface Topic {
  title: string;
  history: string[];
}

const topicList = (topics: Topic[]): string => topics.map(({ title, history }) => [title, ...history.map((bullet) => `- ${bullet}`)].join("\n")).join("\n\n") || "none yet";

type Decision = Record<(typeof DECISION_FIELDS)[number] | "background" | "recommendation" | "about", string> & { options: string[] };

function decisionOf(input: unknown): Decision {
  const { code, question, background, options, recommendation, about } = asRecord(input);
  return {
    code: line(code),
    question: line(question),
    background: text(background),
    options: Array.isArray(options) ? options.map(line).filter(Boolean) : [],
    recommendation: line(recommendation),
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
    description: "Log a milestone of this session for the user's overview: a usable result, a decision, a blocker. Never progress or passing checks.",
    inputSchema: {
      type: "object",
      properties: {
        topic: { type: "string", description: 'The big subject in 1 to 3 words, reused while it goes on, e.g. "Session overview"' },
        status: { type: "string", description: 'The shortest title that carries the whole message, e.g. "Second press opens factory view", not "New press order"' },
        done: {
          type: "array",
          items: { type: "string" },
          description: "Only what the title leaves open, in short bullets. Often omitted",
        },
        history: {
          type: "array",
          items: { type: "string" },
          description: "All milestones of the topic so far, a few words each: replaces its list. Leave it out to get your lists back, nothing is logged then",
        },
        decisions: {
          type: "array",
          description: "What waits for the user, one line each, in all conciseness. New or reworded only: earlier ones stay open by themselves",
          items: {
            type: "object",
            properties: {
              code: { type: "string", description: "Its code in the chat, never reused: D4 for a decision, Q2 for an open question, A5 for a to-do only the user can do" },
              question: { type: "string", description: "The shortest line that says what to decide or do" },
              background: { type: "string", description: "Only if the line needs context, always when the choice is risky or final: a few sentences, a table or bullets that show what it is about. Folded below the line" },
              options: {
                type: "array",
                items: { type: "string" },
                description: "Only for a real choice between alternatives, shown as O1, O2, ... Omit for yes or no",
              },
              recommendation: { type: "string", description: "A few words that end the line, e.g. I recommend it" },
              about: { type: "string", description: "Id of its factory record, e.g. plan-3" },
            },
            required: [...DECISION_FIELDS],
            additionalProperties: false,
          },
        },
        settled: {
          type: "array",
          description: "Open decisions the user decided in other words, or that became moot",
          items: {
            type: "object",
            properties: {
              code: { type: "string" },
              answer: { type: "string", description: "The outcome in a few words" },
            },
            required: ["code", "answer"],
            additionalProperties: false,
          },
        },
      },
      required: ["topic", "status"],
      additionalProperties: false,
    },
    async call(input, { session }) {
      const [topic, status, done, history] = [line(input.topic), line(input.status), bulletsOf(input.done), bulletsOf(input.history)];
      if (!topic || !status) return refusal("Pass a `topic` and a `status`.");
      const decisions = Array.isArray(input.decisions) ? input.decisions.map(decisionOf) : [];
      const settled = Array.isArray(input.settled) ? input.settled.map(settledOf) : [];
      const isIncomplete = decisions.some((decision) => DECISION_FIELDS.some((field) => decision[field] === ""));
      if (isIncomplete) return refusal("Give every decision a `code` and a `question`.");
      if (settled.some(({ code, answer }) => !code || !answer)) return refusal("Give everything `settled` its `code` and `answer`.");
      return answerUnlessRefused(async () => {
        if (history.length === 0) {
          const topics = await deps.requestBackend<Topic[]>("GET", threadPath(session, "log/topics"));
          return `Nothing was logged: pass \`history\`, the whole list of the topic. The topics so far:\n\n${topicList(topics)}`;
        }
        const news = done.map((bullet) => `- ${bullet}`).join("\n");
        await deps.requestBackend("POST", threadPath(session, "log"), { body: { topic, status, done: news, history, decisions, settled } });
        return "Logged.";
      });
    },
  };
  return [tool];
};
