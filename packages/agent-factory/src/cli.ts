#!/usr/bin/env bun
/**
 * `factory`: every core action (`core.ts`) on the command line. It only parses arguments, calls `callAction` and
 * prints the agent's text or, with `--json`, the full view.
 * `--tool` answers as the Pi factory tool (`callFactoryTool`): one JSON document on stdout, `{text, result, card}` or
 * `{error}` (the agent's line), so a session runs every call in the checkout's current code (`actions/factory-call.ts`); an
 * orchestrator's own wave comes from `AGENT_VALUE.orchestratorWave`, one of its agent values.
 * `--view` answers `{card, text}` for `{params, result}` on stdin, `--tool-spec` the `factory` tool's description and
 * schema for the role: the plugin renders and registers through them, importing no core module.
 * `--call` answers as `callAction` for the plugin (`factoryCall`) and for a start from another release
 * (`startInRelease`, contract release-starts): no role check, no view; one JSON line, `{result}` or
 * `{error: {code, message, detail?}}`. Exit codes of both: 0, 1, and 2 for `invalid`. Also `factory actions`,
 * `factory <action> --help`, `--help`, `--core-path` and `factory slot [--use <use>] -- <command...>` (a command on cores
 * booked by its use, `core-budget.ts`) and `factory borrow -- <command...>` (a probe in a prepared folder borrowed at the
 * caller's HEAD, `borrowed-folder.ts`, for a reading agent of the factory; its agent values name the lease's owner).
 * `--help` in place of the command of either prints the usage and books nothing.
 *
 * - `--call` loads only the called action's namespace, as a program reads through a fresh process every time: `callAction`
 *   comes from `actions/action-loading.ts`, and the forms that need the whole table import it where they use it
 * - An action called in a session's read-only view runs outside it (`runCallOutsideView`); the commands of `slot` and `borrow`
 *   stay inside: an agent chose them
 * - A scout thread's id is only among its agent values: `nameCallingScout` puts it into the environment, where the actions look
 * - A `FactoryError` goes to stderr as `factory: <code>: <message>`, exit 1 (`invalid`: exit 2)
 */
import { join } from "node:path";
import { agentError, factoryToolError } from "./views/agent-view.ts";
import { callAction } from "./actions/action-loading.ts";
import type { ToolRole } from "./agents/agent-roles.ts";
import { saveDeadTaskWork } from "./task/prepare-branch.ts";
import { borrowOwner, runInBorrowedFolder } from "./pool/borrowed-folder.ts";
import { runBookedAttached, type CoreRequest } from "./pool/core-budget.ts";
import { errorText, FactoryError } from "./base/util.ts";
import { closeEngine } from "./base/engine.ts";
import { runCallOutsideView } from "./base/read-only-view.ts";
import { AGENT_VALUE, agentValues } from "./base/agent-values.ts";

const SLOT_USES: readonly CoreRequest["use"][] = ["check", "suite", "probe", "measurement"];
const USE_FLAG = "--use";
const USAGE = "usage: factory <action> [<json params> | -] [--json | --tool | --call] | factory actions [<name>] [--json] | factory <action> --help | factory slot [--use check|suite|probe|measurement] -- <command...> | factory borrow -- <command...> | factory --core-path | factory --help";
const JSON_FLAG = "--json";
const TOOL_FLAG = "--tool";
const CALL_FLAG = "--call";
const VIEW_FLAG = "--view";

async function helpText(): Promise<string> {
  const { ACTIONS } = await import("./core.ts");
  const lines = Object.entries(ACTIONS).map(([name, spec]) => `${name}  ${spec.summary}`);
  return [USAGE, ...lines].join("\n");
}

async function readParams(arg: string | undefined): Promise<unknown> {
  if (arg === undefined) return {};
  const text = arg === "-" ? await Bun.stdin.text() : arg;
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new FactoryError("invalid", `params are not valid JSON: ${errorText(error)}`);
  }
}

const asFactoryError = (error: unknown) => (error instanceof FactoryError ? error : new FactoryError("failed", errorText(error)));
const exitCodeOf = (error: unknown) => (error instanceof FactoryError && error.code === "invalid" ? 2 : 1);

function fail(error: unknown, json: boolean): number {
  const factoryError = asFactoryError(error);
  const text = json ? `${factoryError.code}: ${factoryError.message}` : agentError({ code: factoryError.code, message: factoryError.message, detail: factoryError.detail });
  process.stderr.write(`factory: ${text}\n`);
  return exitCodeOf(factoryError);
}

function failTool(error: unknown): number {
  process.stdout.write(`${JSON.stringify({ error: factoryToolError(error) })}\n`);
  return exitCodeOf(error);
}

function failCall(error: unknown): number {
  const { code, message, detail } = asFactoryError(error);
  process.stdout.write(`${JSON.stringify({ error: { code, message, detail } })}\n`);
  return exitCodeOf(error);
}

function printJson(value: unknown): void {
  process.stdout.write(`${JSON.stringify(value, null, 2)}\n`);
}

/** `factory <action> [<params>] --tool`: the factory tool's answer or failure as one JSON document. */
async function toolCall(action: string, arg: string | undefined, signal: AbortSignal): Promise<number> {
  try {
    const { callFactoryTool } = await import("./actions/factory-tool.ts");
    const params = await readParams(arg);
    const answer = await callFactoryTool({ ...(params as object), action }, (process.env[AGENT_VALUE.agentRole] ?? "supervisor") as ToolRole, {
      cwd: process.cwd(),
      signal,
      origin: process.env[AGENT_VALUE.sessionId],
      wave: process.env[AGENT_VALUE.orchestratorWave],
    });
    process.stdout.write(`${JSON.stringify(answer)}\n`);
    return 0;
  } catch (error) {
    return failTool(error);
  }
}

/** `factory <action> [<params>] --call`: the action's result or error as one JSON line. */
async function plainCall(action: string, arg: string | undefined, signal: AbortSignal): Promise<number> {
  try {
    const params = await readParams(arg);
    const result = await callAction(action, params, { cwd: process.cwd(), signal, origin: process.env[AGENT_VALUE.sessionId] });
    process.stdout.write(`${JSON.stringify({ result })}\n`);
    return 0;
  } catch (error) {
    return failCall(error);
  }
}

/** `factory <action> [<params>] --view`: the card and text of `{params, result}` as one JSON document. */
async function viewCall(action: string, arg: string | undefined): Promise<number> {
  try {
    const { actionView } = await import("./actions/factory-tool.ts");
    const { params, result } = (await readParams(arg)) as { params: unknown; result: unknown };
    process.stdout.write(`${JSON.stringify(actionView(action, params, result))}\n`);
    return 0;
  } catch (error) {
    return failTool(error);
  }
}

/** `factory --tool-spec`: the description and schema of the `factory` tool offered to the role in `AGENT_VALUE.agentRole`. */
async function toolSpec(): Promise<number> {
  const { factoryToolDescription, factoryToolParameters, offeredActions } = await import("./actions/factory-tool.ts");
  const offered = offeredActions((process.env[AGENT_VALUE.agentRole] ?? "supervisor") as ToolRole);
  printJson({ description: factoryToolDescription(offered), parameters: factoryToolParameters(offered) });
  return 0;
}

/** `factory actions [<name>] [--json]`. */
async function actions(name: string | undefined, json: boolean): Promise<number> {
  const { ACTIONS } = await import("./core.ts");
  const { agentActions } = await import("./actions/action.ts");
  if (name !== undefined && !Object.hasOwn(ACTIONS, name)) return fail(new FactoryError("not_found", `no action ${name}`), json);
  if (json) printJson(name === undefined ? ACTIONS : ACTIONS[name as keyof typeof ACTIONS]);
  else process.stdout.write(`${agentActions(ACTIONS, name)}\n`);
  return 0;
}

/** Puts the calling scout's id into the environment, where `scouts.start` refuses a scout. */
function nameCallingScout(): void {
  const scoutId = agentValues()[AGENT_VALUE.scoutId];
  if (scoutId !== undefined) process.env[AGENT_VALUE.scoutId] = scoutId;
}

/** `factory slot [--use <use>] -- <command...>`. */
async function slotCall(args: string[]): Promise<number> {
  const [requestedUse, command] = args[0] === USE_FLAG ? [args[1], args.slice(2)] : ["probe", args];
  const use = SLOT_USES.find((allowed) => allowed === requestedUse);
  if (use === undefined) return fail(new FactoryError("invalid", `${USE_FLAG} takes one of ${SLOT_USES.join(", ")}, got ${requestedUse ?? "nothing"}`), false);
  return commandCall("slot", command, (argv) => runBookedAttached(argv, { use, by: "agent" }));
}

/** `factory borrow -- <command...>`. */
async function borrowCall(args: string[]): Promise<number> {
  return commandCall("borrow", args, (argv) => runInBorrowedFolder(argv, { cwd: process.cwd(), owner: borrowOwner(), saveDeadHolderWork: saveDeadTaskWork }));
}

/** Runs the command of `args` through `run`: its exit code, 127 when it could not run. `--help` instead of a command books nothing. */
async function commandCall(name: "slot" | "borrow", args: string[], run: (argv: string[]) => Promise<number>): Promise<number> {
  if (args[0] === "--help" || args[0] === "-h") {
    process.stdout.write(`${USAGE}\n`);
    return 0;
  }
  const argv = args[0] === "--" ? args.slice(1) : args;
  if (argv.length === 0) {
    process.stderr.write(`${USAGE}\n`);
    return 2;
  }
  try {
    return await run(argv);
  } catch (error) {
    process.stderr.write(`factory: ${name}: ${errorText(error)}\n`);
    return 127;
  }
}

async function main(args: string[]): Promise<number> {
  const [first, ...rest] = args;
  if (first === "--help" || first === "-h") {
    process.stdout.write(`${await helpText()}\n`);
    return 0;
  }
  if (first === "--core-path") {
    process.stdout.write(`${join(import.meta.dirname, "core.ts")}\n`);
    return 0;
  }
  if (first === "--tool-spec") return toolSpec();
  if (first === "slot") return slotCall(rest);
  if (first === "borrow") return borrowCall(rest);
  const json = rest.includes(JSON_FLAG);
  if (rest.includes("--help") || rest.includes("-h")) {
    if (first !== "actions") return actions(first, json);
    process.stdout.write(`${await helpText()}\n`);
    return 0;
  }
  const tool = rest.includes(TOOL_FLAG);
  const call = rest.includes(CALL_FLAG);
  const view = rest.includes(VIEW_FLAG);
  const positional = rest.filter((arg) => arg !== JSON_FLAG && arg !== TOOL_FLAG && arg !== CALL_FLAG && arg !== VIEW_FLAG);
  if (first === undefined || positional.length > 1) {
    process.stderr.write(`${USAGE}\n`);
    return 2;
  }
  if (first === "actions") return actions(positional[0], json);
  if (view) return viewCall(first, positional[0]);
  try {
    const outsideExitCode = await runCallOutsideView();
    if (outsideExitCode !== null) return outsideExitCode;
  } catch (error) {
    if (tool) return failTool(error);
    return call ? failCall(error) : fail(error, json);
  }
  nameCallingScout();
  // tasks.wait can block for an hour; Ctrl-C ends it through the abort signal the core honours.
  const abort = new AbortController();
  process.once("SIGINT", () => abort.abort());
  if (tool) return toolCall(first, positional[0], abort.signal);
  if (call) return plainCall(first, positional[0], abort.signal);
  try {
    const params = await readParams(positional[0]);
    const result = await callAction(first, params, { cwd: process.cwd(), signal: abort.signal, origin: process.env[AGENT_VALUE.sessionId] });
    const { actionView, hasView } = await import("./actions/factory-tool.ts");
    if (json || !hasView(first)) printJson(result);
    else process.stdout.write(`${actionView(first, params, result).text}\n`);
    return 0;
  } catch (error) {
    return fail(error, json);
  }
}

process.exitCode = await main(process.argv.slice(2));
await closeEngine();
