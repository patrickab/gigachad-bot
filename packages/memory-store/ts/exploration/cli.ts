/**
 * The command line of the exploration plugin, reached as `memory-store exploration ...` through `ts/cli/main.ts`.
 * - `add`, `list` and `judge` run the tool a finder or judge gets from `index.ts`, so shell and tool meet the same
 *   refusals and answers
 * - `settle`, `close` and `reopen` have no tool: they call the library of `index.ts`, for many findings in one append
 * - Data is one JSON object, never a flag per field: a problem holds backticks and quotes, which break in a shell
 */
import { parseArgs } from "node:util";
import { MemoryStoreError } from "../plugin-kit.ts";
import {
  explorationTool, renderOverview, renderReport, reopenFindings, resolveFindings, startExploration,
  type ExplorationRole, type ExplorationStart, type Resolution,
} from "./index.ts";

const USAGE = `usage:
  memory-store [--root <dir>] exploration start <exploration> [--data <json>]
  memory-store [--root <dir>] exploration add <exploration> [--data <json>]
  memory-store [--root <dir>] exploration list <exploration> [<finding id>] [--impact <impact>] [--category <category>] [--area <area>] [--status <status>] [--all]
  memory-store [--root <dir>] exploration judge <exploration> <finding id> --seq <n> [--data <json>]
  memory-store [--root <dir>] exploration settle <exploration> <finding id>... --commit <commit> --reason <text> [--obsolete]
  memory-store [--root <dir>] exploration close <exploration> <finding id>... --reason <text>
  memory-store [--root <dir>] exploration reopen <exploration> <finding id>...
  memory-store [--root <dir>] exploration overview <exploration>
  memory-store [--root <dir>] exploration report <exploration> [--all]

Findings of a search through a repository, by convention at <repository>/explorations/<name>.
A finding is open once a judge confirmed it, until it is settled (done) or closed (not wanted): overview shows the open
ones and what waits for a judge. list counts everything unresolved, rejected findings and duplicates too. A finding id may be its number alone: 12 is finding-12.
  --root <dir>    root directory (default: MEMORY_STORE_ROOT or ~/.pi/memory_store)
  --data <json>   start, add, judge: one JSON object (default: stdin, best as a quoted heredoc) with
                    start: goal, yardstick, repository
                    add:   title, category, impact, problem, evidence, optionally area, and for a finding
                           about a boundary: boundary. evidence is a list with at least one entry, each
                           {"file", "line"} or {"command", "input" and/or "output"}
                    judge: status with status_reason, gain, complexity, impact, duplicate_of
  --all           list, report: resolved findings too, not only the unresolved ones
  --commit <c>    settle: the commit the findings were checked at
  --reason <text> settle, close: why, the same for every finding named
  --obsolete      settle: the problem went away without a fix of its own
  --seq <n>       judge: the seq the finding was last seen at, as list shows it
`;

export const EXPLORATION_OPTIONS = {
  root: { type: "string" },
  data: { type: "string" },
  seq: { type: "string" },
  impact: { type: "string" },
  category: { type: "string" },
  area: { type: "string" },
  status: { type: "string" },
  commit: { type: "string" },
  reason: { type: "string" },
  obsolete: { type: "boolean" },
  all: { type: "boolean" },
  help: { type: "boolean", short: "h" },
} as const;

type Flag = "all" | "obsolete";
type Values = { [Option in Exclude<keyof typeof EXPLORATION_OPTIONS, "help" | Flag>]?: string } & { [Option in Flag]?: boolean };
type Output = { exitCode: number; stdout: string; stderr: string };
type Invocation = { exploration: string; findingIds: string[]; values: Values; readStdin: () => Promise<string> };

interface Command {
  /** The fewest and the most finding ids it takes. */
  findingIds: [least: number, most: number];
  options: (keyof Values)[];
  /** Answers what stdout shows. */
  run: (invocation: Invocation) => Promise<string>;
}

/** Exit 2 with the usage text. */
class UsageError extends Error {}
/** Exit 1 with the message. */
class CommandError extends Error {}

async function readData({ values, readStdin }: Invocation): Promise<Record<string, unknown>> {
  const source = values.data ?? (await readStdin());
  let data: unknown;
  try {
    data = JSON.parse(source);
  } catch (error) {
    throw new CommandError(`invalid_json: ${(error as Error).message}`);
  }
  const isObject = typeof data === "object" && data !== null && !Array.isArray(data);
  if (!isObject) throw new CommandError("invalid_json: data must be one JSON object");
  return data as Record<string, unknown>;
}

/** Runs one call of the role's tool on the findings; throws CommandError with the tool's refusal. */
async function callTool(role: ExplorationRole, { exploration, values }: Invocation, params: Record<string, unknown>): Promise<string> {
  const tool = await explorationTool(exploration, role, { root: values.root });
  const answer = await tool.execute("cli", { record: "finding", ...params });
  const answerText = answer.content.map((part) => part.text).join("\n");
  if (answer.isError) throw new CommandError(answerText);
  return `${answerText}\n`;
}

/** Resolves every finding named and answers which; only a closed one needs no commit. */
async function resolveNamed({ exploration, findingIds, values }: Invocation, resolution: Resolution["resolution"], done: string): Promise<string> {
  if (values.reason === undefined) throw new UsageError(`${done === "closed" ? "close" : "settle"} needs --reason <text>`);
  if (resolution !== "dropped" && values.commit === undefined) throw new UsageError("settle needs --commit <commit>");
  await resolveFindings(exploration, findingIds, { resolution, commit: values.commit, reason: values.reason }, "cli", { root: values.root });
  return `${done} ${findingIds.join(", ")}\n`;
}

const COMMANDS: Record<string, Command> = {
  start: {
    findingIds: [0, 0], options: ["data"],
    run: async (invocation) => {
      const { exploration, values } = invocation;
      // startExploration checks the fields itself.
      await startExploration(exploration, (await readData(invocation)) as ExplorationStart, { root: values.root });
      return `exploration ${exploration} started\n`;
    },
  },
  add: {
    findingIds: [0, 0], options: ["data"],
    run: async (invocation) => callTool("finder", invocation, { op: "add", data: await readData(invocation) }),
  },
  list: {
    findingIds: [0, 1], options: ["impact", "category", "area", "status", "all"],
    run: async (invocation) => {
      const { impact, category, area, status } = invocation.values;
      const [id] = invocation.findingIds;
      // A finding asked for by its id is shown whatever its state.
      const all = id === undefined ? invocation.values.all : undefined;
      return callTool("finder", invocation, { op: "list", id, data: { impact, category, area, status, all } });
    },
  },
  judge: {
    findingIds: [1, 1], options: ["seq", "data"],
    run: async (invocation) => {
      const seq = invocation.values.seq ?? "";
      if (!/^\d+$/.test(seq)) throw new UsageError("judge needs --seq <n>, a whole number");
      const verdict = await readData(invocation);
      // A former duplicate with another verdict must not keep the link to its original.
      const dropsLink = verdict.status !== undefined && verdict.status !== "duplicate";
      const data = dropsLink ? { duplicate_of: "", ...verdict } : verdict;
      return callTool("judge", invocation, { op: "edit", id: invocation.findingIds[0], based_on_seq: Number(seq), data });
    },
  },
  settle: {
    findingIds: [1, Infinity], options: ["commit", "reason", "obsolete"],
    run: (invocation) => resolveNamed(invocation, invocation.values.obsolete ? "obsolete" : "fixed", "settled"),
  },
  close: {
    findingIds: [1, Infinity], options: ["reason"],
    run: (invocation) => resolveNamed(invocation, "dropped", "closed"),
  },
  reopen: {
    findingIds: [1, Infinity], options: [],
    run: async ({ exploration, findingIds, values }) => {
      await reopenFindings(exploration, findingIds, "cli", { root: values.root });
      return `reopened ${findingIds.join(", ")}\n`;
    },
  },
  overview: {
    findingIds: [0, 0], options: [],
    run: ({ exploration, values }) => renderOverview(exploration, { root: values.root }),
  },
  report: {
    findingIds: [0, 0], options: ["all"],
    run: ({ exploration, values }) => renderReport(exploration, { root: values.root, all: values.all }),
  },
};

/** `12` and `finding-12` name the same finding. */
const findingIdOf = (argument: string): string => (/^\d+$/.test(argument) ? `finding-${argument}` : argument);

function parse(argv: readonly string[]): { command: Command } & Omit<Invocation, "readStdin"> {
  let parsed;
  try {
    parsed = parseArgs({ args: [...argv], options: EXPLORATION_OPTIONS, strict: true, allowPositionals: true });
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  const [, name, exploration, ...findingArguments] = parsed.positionals;
  if (name === undefined) throw new UsageError("exploration: a command is required");
  const command = Object.hasOwn(COMMANDS, name) ? COMMANDS[name] : undefined;
  if (!command) throw new UsageError(`unknown command 'exploration ${name}'`);

  const values: Values = parsed.values;
  const allowed = ["root", "help", ...command.options];
  const foreignOption = Object.keys(parsed.values).find((option) => !allowed.includes(option));
  if (foreignOption !== undefined) throw new UsageError(`exploration ${name} does not take --${foreignOption}`);

  const [least, most] = command.findingIds;
  if (exploration === undefined || findingArguments.length < least) throw new UsageError(`exploration ${name}: missing arguments`);
  if (findingArguments.length > most) throw new UsageError(`exploration ${name}: too many arguments`);
  return { command, exploration, findingIds: findingArguments.map(findingIdOf), values };
}

/** One invocation: `argv` as `memory-store` got it, its first positional `exploration`. */
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output> {
  if (argv.includes("-h") || argv.includes("--help")) return { exitCode: 0, stdout: USAGE, stderr: "" };
  try {
    const { command, ...invocation } = parse(argv);
    return { exitCode: 0, stdout: await command.run({ ...invocation, readStdin }), stderr: "" };
  } catch (error) {
    if (error instanceof UsageError) return { exitCode: 2, stdout: "", stderr: `${USAGE}memory-store: error: ${error.message}\n` };
    if (error instanceof CommandError) return { exitCode: 1, stdout: "", stderr: `error: ${error.message}\n` };
    if (error instanceof MemoryStoreError) return { exitCode: 1, stdout: "", stderr: `error: ${error.code}: ${error.message}\n` };
    throw error;
  }
}
