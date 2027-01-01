// The `browser` tool: an agent drives its thread's own Chrome with agent-browser commands, one or a batch, and gets
// text and scaled screenshots back. Commands that would reach another browser or session are refused.
// Opening the session's app preview starts it, on a new copy of the development data with `--fresh-data`.
import type { Json, JsonSchema, SessionId } from "harness-bridge";
import { FAILURE_SNAPSHOT_ARGS, withPageAfterFailure } from "harness-bridge/failed-browser-command";
import type { Tool, ToolContext, ToolImage, ToolResult } from "harness-bridge/tools";
import { type AgentBrowser, type BrowserCommandOutput, browserSessions, HumanHoldsControlError, parseJsonResponse } from "./browserSessions";
import { errorMessage } from "../json";
import { BackendError, threadPath } from "./backend";
import { canUseUserScope } from "./childEnv";
import type { ToolDeps, ToolFactory } from "./deps";

export type ScreenshotLevel = "low" | "medium" | "high";

/**
 * Start the app preview of the session's workspace when `url` is its address, and wait until it answers; `error` says why it failed.
 * `freshData` restarts it on a new copy of the development data; `notice` tells that data saved in it was replaced.
 */
type OpenPreview = (
  session: SessionId,
  url: string,
  freshData: boolean,
  signal: AbortSignal,
) => Promise<{ error: string | null; notice?: string | null }>;

type ScaledScreenshot = { image: ToolImage; width: number; height: number };

const TOOL_NAME = "browser";
const PIXEL_BUDGET_BY_LEVEL: Record<ScreenshotLevel, number> = { low: 150_000, medium: 400_000, high: 1_000_000 };
const DEFAULT_LEVEL: ScreenshotLevel = "medium";
const JPEG_QUALITY = 80;
const MAX_FULL_PAGE_VIEWPORTS = 2;
const MAX_TEXT_CHARS = 6_000;
const KEPT_OUTPUTS_PER_SESSION = 10;
const IDLE_CHECK_INTERVAL_MS = 60_000;
const SNAPSHOT_DEFAULT_FLAGS = ["-i", "-c"];
// The tool's own flag, which agent-browser never gets.
const FRESH_DATA_FLAG = "--fresh-data";
const FRESH_DATA_SCOPE = `${FRESH_DATA_FLAG} is for the session's app preview: use it with \`open <preview address>\``;

// Security boundary: these flags point a command at another session, profile or browser, or change how it launches.
const REFUSED_FLAGS = new Set([
  "--session", "--namespace", "--profile", "--cdp", "--auto-connect", "--no-auto-connect", "--provider", "-p",
  "--executable-path", "--config", "--restore", "--restore-save", "--session-name", "--state", "--extension",
  "--init-script", "--enable", "--args", "--headed", "--engine", "--relaunch", "--all", "--allowed-domains",
  "--action-policy", "--confirm-actions", "--proxy", "--json",
]);
// Security boundary: these commands reach beyond this thread's browser or break the user's stream.
const REFUSED_COMMANDS = new Set(["batch", "connect", "dashboard", "mcp", "chat", "install", "upgrade", "plugin", "auth", "stream", "doctor", "poppy"]);
const READ_ONLY_COMMANDS = new Set(["snapshot", "get", "is", "screenshot", "console", "errors", "wait", "session", "skills"]);
/** Commands that only read with these subcommands; `undefined` is the bare command. */
const READ_ONLY_SUBCOMMANDS: Record<string, (string | undefined)[]> = {
  tab: [undefined, "list"],
  cookies: [undefined, "get"],
  network: ["requests"],
  diff: ["snapshot", "screenshot"],
};

const INPUT_SCHEMA: JsonSchema = {
  type: "object",
  properties: {
    command: { type: "string", description: "One agent-browser command in CLI style, e.g. `open example.com`, `click @e3`, `fill @e5 \"some text\"`" },
    commands: { type: "array", items: { type: "string" }, description: "Several commands, run in order; stops at the first failure" },
    level: {
      type: "string",
      enum: ["low", "medium", "high"],
      description: "Screenshot pixel budget: low 0.15 MP (layout only), medium 0.4 MP (default), high 1.0 MP",
    },
    output: { type: "string", description: "Id of a truncated output (named in its result): returns its full text" },
  },
};

const DESCRIPTION = [
  "Drive this thread's own Chrome through agent-browser commands; the user can watch it and take control in the Browser panel.",
  "Pass `command` (one, CLI style without the `agent-browser` prefix) or `commands` (a batch).",
  "If you have codemode, script a path you already know in one codemode call and return only what you need.",
  "Quote an argument with spaces as in a shell. `eval` takes the rest of the line as its script, and a `[...]` selector is passed on as written.",
  "`snapshot` alone means `snapshot -i -c` (interactive elements, compact); with any flag your flags apply as given. Use refs (@eN) from the latest snapshot.",
  "Without a ref, click by name with `find role button click --name \"Save\"`: `find text` misses an element that has another element inside, e.g. an icon.",
  "Screenshots (`screenshot`, `screenshot --full`, or an element crop `screenshot <selector>`) are scaled to `level`: low 0.15 MP shows layout only,",
  "medium 0.4 MP is the default, high 1.0 MP. Weaker vision models need high or an element crop to read text.",
  "Full-page shots taller than 2 viewports are refused above low: scroll or crop instead.",
  "Long output is truncated; read it whole with `output: <id>`.",
  "While the user holds control, action commands are refused; reads (snapshot, get, screenshot, ...) still work.",
].join(" ");

export const browserTools: ToolFactory = (deps) => registerBrowserTools(deps, browserSessions);

/** The `browser` tool over `browser`, whose browsers end when idle, with their session and, without a user scope to outlive it, with genai-host. */
export function registerBrowserTools({ lifecycle, requestBackend }: ToolDeps, browser: AgentBrowser, hasUserScope = canUseUserScope()): Tool[] {
  let idleCheck: ReturnType<typeof setInterval> | undefined;
  lifecycle.onStarted(async () => {
    idleCheck = setInterval(() => {
      browser.releaseIdle().catch((error) => console.error(`genai-host: releasing idle browsers failed: ${String(error)}`));
    }, IDLE_CHECK_INTERVAL_MS);
  });
  lifecycle.onSessionDeleted((session) => browser.close(session));
  lifecycle.onClose(async () => {
    clearInterval(idleCheck);
    if (!hasUserScope) await browser.releaseAll();
  });
  return createBrowserTools(browser, (session, url, freshData, signal) =>
    requestBackend("POST", threadPath(session, "workspace/preview/open"), { body: { url, fresh_data: freshData }, signal }),
  );
}

export function createBrowserTools(browser: AgentBrowser, openPreview: OpenPreview): Tool[] {
  const outputsBySession = new Map<SessionId, Map<string, string>>();
  const shownNoticesBySession = new Map<SessionId, Set<string>>();
  let outputCount = 0;

  /** `text` cut to the limit; a longer one is kept whole under an id the cut text names. */
  function capText(session: SessionId, text: string): string {
    if (text.length <= MAX_TEXT_CHARS) return text;
    outputCount += 1;
    const id = `out-${outputCount}`;
    const outputs = outputsBySession.get(session) ?? new Map<string, string>();
    outputs.set(id, text);
    if (outputs.size > KEPT_OUTPUTS_PER_SESSION) outputs.delete(outputs.keys().next().value!);
    outputsBySession.set(session, outputs);
    return `${text.slice(0, MAX_TEXT_CHARS)}\n[truncated: ${MAX_TEXT_CHARS} of ${text.length} chars shown; full text: browser output="${id}"]`;
  }

  function storedOutput(session: SessionId, id: string): string {
    const text = outputsBySession.get(session)?.get(id);
    if (text === undefined) throw new Error(`no stored output ${id} in this thread; only the last ${KEPT_OUTPUTS_PER_SESSION} are kept`);
    return text;
  }

  async function runCommand(
    command: string,
    level: ScreenshotLevel,
    context: ToolContext,
    report: (notice: string) => void,
  ): Promise<{ text: string; image?: ToolImage }> {
    const { argv: browserArgv, isFreshData } = takeFreshDataFlag(parseCommand(command));
    const localUrl = openedLocalUrl(browserArgv);
    if (isFreshData && localUrl === undefined) throw new Error(FRESH_DATA_SCOPE);
    const argv = withSnapshotDefaults(browserArgv);
    if (argv[0] === "screenshot") return takeScreenshot(browser, argv, level, context);
    if (localUrl !== undefined) {
      const notice = await startPreviewAt(localUrl, isFreshData, context);
      if (notice !== undefined) report(notice);
    }
    const output = await browser.run(context.session, argv, { isAction: isActionCommand(argv), signal: context.signal });
    if (output.exitCode === 0) return { text: output.stdout.trim() || "done" };
    const readPage = async () => {
      const page = await browser.run(context.session, [...FAILURE_SNAPSHOT_ARGS], { isAction: false, signal: context.signal });
      return page.exitCode === 0 ? page.stdout : "";
    };
    throw new Error(await withPageAfterFailure(argv[0], failureText(output, command), readPage));
  }

  /** Starts the preview at `url` and returns its notice, unless the session has been shown it. */
  async function startPreviewAt(url: string, freshData: boolean, { session, signal }: ToolContext): Promise<string | undefined> {
    // Replacing the data cannot wait for agent-browser to refuse the action.
    if (freshData && browser.control(session).holder === "human") throw new HumanHoldsControlError();
    let answer: Awaited<ReturnType<OpenPreview>>;
    try {
      answer = await openPreview(session, url, freshData, signal);
    } catch (failure) {
      if (!(failure instanceof BackendError)) throw failure;
      if (freshData) throw new Error(`${FRESH_DATA_SCOPE} (${failure.detail})`);
      // A session without a thread or workspace has no preview: the address is opened as it is.
      return undefined;
    }
    if (answer.error !== null) throw new Error(`the app preview did not start: ${answer.error}`);
    return answer.notice ? unshownNotice(session, answer.notice) : undefined;
  }

  function unshownNotice(session: SessionId, notice: string): string | undefined {
    const shownNotices = shownNoticesBySession.get(session) ?? new Set<string>();
    if (shownNotices.has(notice)) return undefined;
    shownNoticesBySession.set(session, shownNotices.add(notice));
    return notice;
  }

  async function call(input: { [key: string]: Json }, context: ToolContext): Promise<ToolResult> {
    if (typeof input.output === "string") return { text: storedOutput(context.session, input.output) };
    const commands = requireCommands(input);
    const level = requireLevel(input.level);
    const isBatch = commands.length > 1;
    const sections: string[] = [];
    const images: ToolImage[] = [];
    let isError = false;
    for (const command of commands) {
      try {
        const { text, image } = await runCommand(command, level, context, (notice) => sections.push(notice));
        sections.push(isBatch ? `$ ${command}\n${text}` : text);
        if (image !== undefined) images.push(image);
      } catch (error) {
        const message = errorMessage(error);
        sections.push(isBatch ? `$ ${command}\n${message}\n(batch stopped)` : message);
        isError = true;
        break;
      }
    }
    return { text: capText(context.session, sections.join("\n\n")), images, isError };
  }

  return [{ name: TOOL_NAME, description: DESCRIPTION, inputSchema: INPUT_SCHEMA, call }];
}

function requireCommands(input: { [key: string]: Json }): string[] {
  const { command, commands } = input;
  const hasCommands = commands !== undefined;
  if ((typeof command === "string") === hasCommands) throw new Error("pass exactly one of `command`, `commands` or `output`");
  if (typeof command === "string") return [command];
  const isListOfStrings = Array.isArray(commands) && commands.length > 0 && commands.every((entry) => typeof entry === "string");
  if (!isListOfStrings) throw new Error("`commands` must be a non-empty list of command strings");
  return commands as string[];
}

function requireLevel(level: Json | undefined): ScreenshotLevel {
  if (level === undefined) return DEFAULT_LEVEL;
  if (level === "low" || level === "medium" || level === "high") return level;
  throw new Error(`level must be low, medium or high, got ${JSON.stringify(level)}`);
}

/** `eval` and the script that is the rest of the line; `-b` takes base64 and splits like any command. */
const EVAL_SCRIPT = /^eval(?!\s+(?:-b|--base64)(?:\s|$))\s+([\s\S]+)$/;
/** A script that is one quoted word as a whole: these quotes belong to the command line, not to the script. */
const ONE_QUOTED_WORD = /^(?:"(?:[^"\\]|\\[\s\S])*"|'[^']*')$/;

/** A command's arguments; a script for `eval` stays as written, or it could answer wrongly without an error. */
function splitCommandLine(command: string): string[] {
  const script = EVAL_SCRIPT.exec(command)?.[1];
  if (script === undefined) return splitWords(command);
  return ["eval", ONE_QUOTED_WORD.test(script) ? splitWords(script)[0] : script];
}

/**
 * Splits as a shell does: whitespace separates, quotes group, backslash escapes (inside "..." only `"` and `\`).
 * A `[...]` outside quotes stays as written: a selector's quotes and spaces belong to it.
 */
function splitWords(command: string): string[] {
  const args: string[] = [];
  let current: string | undefined;
  let quote: '"' | "'" | undefined;
  for (let index = 0; index < command.length; index += 1) {
    const character = command[index];
    if (quote === "'") {
      if (character === "'") quote = undefined;
      else current += character;
      continue;
    }
    if (character === "\\" && index + 1 < command.length) {
      const next = command[index + 1];
      if (quote === undefined || next === '"' || next === "\\") index += 1;
      current = (current ?? "") + command[index];
      continue;
    }
    if (quote === '"') {
      if (character === '"') quote = undefined;
      else current += character;
      continue;
    }
    if (character === '"' || character === "'") {
      quote = character;
      current ??= "";
      continue;
    }
    if (/\s/.test(character)) {
      if (current !== undefined) args.push(current);
      current = undefined;
      continue;
    }
    const end = character === "[" ? closingBracket(command, index) : undefined;
    if (end !== undefined) {
      current = (current ?? "") + command.slice(index, end + 1);
      index = end;
      continue;
    }
    current = (current ?? "") + character;
  }
  if (quote !== undefined) throw new Error(`unterminated ${quote} quote in: ${command}`);
  if (current !== undefined) args.push(current);
  return args;
}

/** Where the `[` at `start` closes, skipping brackets in quotes; undefined when it never does. */
function closingBracket(command: string, start: number): number | undefined {
  let depth = 0;
  let quote: string | undefined;
  for (let index = start; index < command.length; index += 1) {
    const character = command[index];
    if (character === "\\") index += 1;
    else if (quote !== undefined) {
      if (character === quote) quote = undefined;
    } else if (character === '"' || character === "'") quote = character;
    else if (character === "[") depth += 1;
    else if (character === "]") {
      depth -= 1;
      if (depth === 0) return index;
    }
  }
  return undefined;
}

/** The command's arguments, checked to stay within this thread's browser. */
function parseCommand(command: string): string[] {
  const argv = splitCommandLine(command.trim().replace(/^agent-browser\s+/, ""));
  if (argv.length === 0) throw new Error("empty command");
  // The CLI takes global flags first, which would let `--debug connect` past the refused commands.
  const hasFlagBeforeCommand = argv.length > 1 && argv[0].startsWith("-");
  if (hasFlagBeforeCommand) throw new Error(`put the command first and its flags after it, got ${argv[0]} first`);
  if (REFUSED_COMMANDS.has(argv[0])) throw new Error(`\`${argv[0]}\` is not available here: this tool drives only this thread's browser`);
  const boundary = argv.indexOf("--");
  const options = boundary === -1 ? argv : argv.slice(0, boundary);
  const refusedFlag = options.find((arg) => REFUSED_FLAGS.has(arg.split("=")[0]));
  if (refusedFlag !== undefined) throw new Error(`flag ${refusedFlag} is not available here: the browser's session and launch settings are fixed`);
  return argv;
}

/** Splits the tool's own flag off the arguments; behind `--` it is text like any other. */
function takeFreshDataFlag(argv: string[]): { argv: string[]; isFreshData: boolean } {
  const boundary = argv.indexOf("--");
  const optionsEnd = boundary === -1 ? argv.length : boundary;
  const remaining = argv.filter((arg, index) => arg !== FRESH_DATA_FLAG || index >= optionsEnd);
  return { argv: remaining, isFreshData: remaining.length < argv.length };
}

function withSnapshotDefaults(argv: string[]): string[] {
  const isBareSnapshot = argv.length === 1 && argv[0] === "snapshot";
  return isBareSnapshot ? ["snapshot", ...SNAPSHOT_DEFAULT_FLAGS] : argv;
}

/** An unknown command counts as an action. */
function isActionCommand(argv: string[]): boolean {
  const [name, ...rest] = argv;
  if (READ_ONLY_COMMANDS.has(name)) return false;
  const readOnlySubcommands = READ_ONLY_SUBCOMMANDS[name];
  if (readOnlySubcommands === undefined) return true;
  const subcommand = rest.find((arg) => !arg.startsWith("-"));
  return !readOnlySubcommands.includes(subcommand);
}

const NAVIGATION_COMMANDS = new Set(["open", "goto", "navigate", "tab"]);
const LOCAL_ADDRESS = /^(https?:\/\/)?(127\.0\.0\.1|localhost)(:\d+)?([/?#]|$)/i;

/** The address of this machine a command opens, with its scheme. */
function openedLocalUrl([name, ...args]: string[]): string | undefined {
  if (!NAVIGATION_COMMANDS.has(name)) return undefined;
  const address = args.find((arg) => LOCAL_ADDRESS.test(arg));
  if (address === undefined) return undefined;
  return /^https?:/i.test(address) ? address : `http://${address}`;
}

function failureText(output: BrowserCommandOutput, command: string): string {
  const detail = [output.stdout.trim(), output.stderr.trim()].filter(Boolean).join("\n");
  return `${command} failed (exit ${output.exitCode})${detail ? `: ${detail}` : ""}`;
}

type ScreenshotData = { path?: string; changed?: boolean; annotations?: { number: number; ref: string; role: string; name: string }[] };

async function takeScreenshot(browser: AgentBrowser, argv: string[], level: ScreenshotLevel, context: ToolContext): Promise<{ text: string; image?: ToolImage }> {
  const isFullPage = argv.includes("--full") || argv.includes("-f");
  if (isFullPage && level !== "low") await refuseTallPage(browser, level, context);
  const args = ["--json", ...argv];
  const data = parseJsonResponse(await browser.run(context.session, args, { isAction: false, signal: context.signal }), argv) as ScreenshotData;
  if (data.path === undefined) return { text: data.changed === false ? "unchanged since the last screenshot; no new image" : "no image captured" };

  const { image, width, height } = await scaleToBudget(data.path, level);
  const legend = (data.annotations ?? []).map((note) => `[${note.number}] @${note.ref} ${note.role} "${note.name}"`);
  const text = [`screenshot (level ${level}): ${width}x${height} JPEG`, ...legend].join("\n");
  return { text, image };
}

async function refuseTallPage(browser: AgentBrowser, level: ScreenshotLevel, context: ToolContext): Promise<void> {
  const measure = ["--json", "eval", "JSON.stringify([innerHeight, document.documentElement.scrollHeight])"];
  const data = parseJsonResponse(await browser.run(context.session, measure, { isAction: false, signal: context.signal }), measure);
  const [viewportHeight, pageHeight] = JSON.parse(String(data.result)) as [number, number];
  if (pageHeight <= MAX_FULL_PAGE_VIEWPORTS * viewportHeight) return;
  throw new Error(
    `full-page screenshot refused at level ${level}: the page is ${pageHeight}px tall, more than ${MAX_FULL_PAGE_VIEWPORTS} viewports ` +
      `(${viewportHeight}px). Scroll and take viewport screenshots, crop to an element (screenshot <selector>), or use level low for layout only.`,
  );
}

/** The capture at `sourcePath` as a JPEG scaled to the level's pixel budget; `Bun.Image` works off the event loop. */
async function scaleToBudget(sourcePath: string, level: ScreenshotLevel): Promise<ScaledScreenshot> {
  const capture = new Bun.Image(sourcePath);
  const { width: sourceWidth, height: sourceHeight } = await capture.metadata();
  const factor = Math.min(1, Math.sqrt(PIXEL_BUDGET_BY_LEVEL[level] / (sourceWidth * sourceHeight)));
  // Rounding down keeps the delivered size within the budget
  const width = Math.max(1, Math.floor(sourceWidth * factor));
  const height = Math.max(1, Math.floor(sourceHeight * factor));
  if (factor < 1) capture.resize(width, height, { filter: "lanczos3" });
  const data = await capture.jpeg({ quality: JPEG_QUALITY }).toBase64();
  return { image: { data, mimeType: "image/jpeg" }, width, height };
}
