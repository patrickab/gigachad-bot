/**
 * The command line of the exploration plugin, reached as `memory-store exploration ...` through `ts/cli/main.ts`.
 * - `add`, `list` and `judge` run the tool a finder or judge gets from `index.ts`, so shell and tool meet the same
 *   refusals and answers
 * - `resolve` and `reopen` have no tool: they call the library of `index.ts`
 * - Data is one JSON object, never a flag per field: evidence holds backticks and quotes, which break in a shell
 */
import { parseArgs } from "node:util";
import { MemoryStoreError } from "../plugin-kit.ts";
import {
  explorationTool, renderReport, reopenFinding, resolveFinding, startExploration,
  type ExplorationRole, type ExplorationStart, type Resolution,
} from "./index.ts";

const USAGE = `usage:
  memory-store [--root <dir>] exploration start <exploration> [--data <json>]
  memory-store [--root <dir>] exploration add <exploration> [--data <json>]
  memory-store [--root <dir>] exploration list <exploration> [<finding id>] [--rank <rank>] [--kind <kind>] [--area <area>] [--status <status>] [--all]
  memory-store [--root <dir>] exploration judge <exploration> <finding id> --seq <n> [--data <json>]
  memory-store [--root <dir>] exploration resolve <exploration> <finding id> [--data <json>]
  memory-store [--root <dir>] exploration reopen <exploration> <finding id>
  memory-store [--root <dir>] exploration report <exploration> [--all]

Findings of a search through a repository, by convention at <repository>/explorations/<name>.
  --root <dir>    root directory (default: MEMORY_STORE_ROOT or ~/.pi/memory_store)
  --data <json>   start, add, judge, resolve: one JSON object (default: stdin, best as a quoted heredoc) with
                    start: goal, yardstick, repository
                    add:   title, kind, area, file, line, evidence, proposed_change, expected_gain,
                           added_complexity, rank, and for a finding about a boundary: boundary
                    judge: status with status_reason, rank, duplicate_of
                    resolve: resolution (fixed, obsolete or dropped), commit, reason
  --all           list, report: resolved findings too, not only the open ones
  --seq <n>       judge: the seq the finding was last seen at, as list shows it
`;

export const EXPLORATION_OPTIONS = {
  root: { type: "string" },
  data: { type: "string" },
  seq: { type: "string" },
  rank: { type: "string" },
  kind: { type: "string" },
  area: { type: "string" },
  status: { type: "string" },
  all: { type: "boolean" },
  help: { type: "boolean", short: "h" },
} as const;

type Values = { [Option in Exclude<keyof typeof EXPLORATION_OPTIONS, "help" | "all">]?: string } & { all?: boolean };
type Output = { exitCode: number; stdout: string; stderr: string };
type Invocation = { exploration: string; findingId?: string; values: Values; readStdin: () => Promise<string> };

interface Command {
  takesFindingId: "never" | "optional" | "required";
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

const COMMANDS: Record<string, Command> = {
  start: {
    takesFindingId: "never", options: ["data"],
    run: async (invocation) => {
      const { exploration, values } = invocation;
      // startExploration checks the fields itself.
      await startExploration(exploration, (await readData(invocation)) as ExplorationStart, { root: values.root });
      return `exploration ${exploration} started\n`;
    },
  },
  add: {
    takesFindingId: "never", options: ["data"],
    run: async (invocation) => callTool("finder", invocation, { op: "add", data: await readData(invocation) }),
  },
  list: {
    takesFindingId: "optional", options: ["rank", "kind", "area", "status", "all"],
    run: async (invocation) => {
      const { rank, kind, area, status } = invocation.values;
      // A finding asked for by its id is shown whatever its state.
      const all = invocation.findingId === undefined ? invocation.values.all : undefined;
      return callTool("finder", invocation, { op: "list", id: invocation.findingId, data: { rank, kind, area, status, all } });
    },
  },
  judge: {
    takesFindingId: "required", options: ["seq", "data"],
    run: async (invocation) => {
      const seq = invocation.values.seq ?? "";
      if (!/^\d+$/.test(seq)) throw new UsageError("judge needs --seq <n>, a whole number");
      const data = await readData(invocation);
      return callTool("judge", invocation, { op: "edit", id: invocation.findingId, based_on_seq: Number(seq), data });
    },
  },
  resolve: {
    takesFindingId: "required", options: ["data"],
    run: async (invocation) => {
      const { exploration, findingId, values } = invocation;
      // resolveFinding checks the fields itself.
      const resolution = (await readData(invocation)) as unknown as Resolution;
      await resolveFinding(exploration, findingId!, resolution, "cli", { root: values.root });
      return `resolved ${findingId}\n`;
    },
  },
  reopen: {
    takesFindingId: "required", options: [],
    run: async ({ exploration, findingId, values }) => {
      await reopenFinding(exploration, findingId!, "cli", { root: values.root });
      return `reopened ${findingId}\n`;
    },
  },
  report: {
    takesFindingId: "never", options: ["all"],
    run: ({ exploration, values }) => renderReport(exploration, { root: values.root, all: values.all }),
  },
};

function parse(argv: readonly string[]): { command: Command; exploration: string; findingId?: string; values: Values } {
  let parsed;
  try {
    parsed = parseArgs({ args: [...argv], options: EXPLORATION_OPTIONS, strict: true, allowPositionals: true });
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  const [, name, exploration, findingId, ...surplus] = parsed.positionals;
  if (name === undefined) throw new UsageError("exploration: a command is required");
  const command = Object.hasOwn(COMMANDS, name) ? COMMANDS[name] : undefined;
  if (!command) throw new UsageError(`unknown command 'exploration ${name}'`);

  const values: Values = parsed.values;
  const allowed = ["root", "help", ...command.options];
  const foreignOption = Object.keys(parsed.values).find((option) => !allowed.includes(option));
  if (foreignOption !== undefined) throw new UsageError(`exploration ${name} does not take --${foreignOption}`);

  const isFindingIdMissing = command.takesFindingId === "required" && findingId === undefined;
  if (exploration === undefined || isFindingIdMissing) throw new UsageError(`exploration ${name}: missing arguments`);
  const isFindingIdSurplus = command.takesFindingId === "never" && findingId !== undefined;
  if (surplus.length > 0 || isFindingIdSurplus) throw new UsageError(`exploration ${name}: too many arguments`);
  return { command, exploration, findingId, values };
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
