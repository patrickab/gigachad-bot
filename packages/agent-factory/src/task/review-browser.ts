/**
 * The reviewer's browser on the running preview: the values a review with a ready preview gets, the
 * agent-browser commands a `browser` tool call runs. `pool/app-claims.ts` closes the browser.
 * - A call takes one command or a list: all are checked before the first runs, then each is its own agent-browser run,
 *   in order, until one fails or the call is aborted
 * - Each screenshot comes back as an image of the answer, its path in the text
 * - A call reaches only the preview: every run carries the review's `--session` and Chrome's own network restriction to
 *   the preview host (`onlyHostArgs`); `open` takes only a URL of the preview's origin or a path resolved against it
 * - Not agent-browser's `--allowed-domains`: its page JavaScript drops the fragment of a worker's URL (Turbopack's worker
 *   settings) and `WebSocket.OPEN` (Neovim never starts), and misses a service worker's WebSocket and a shared worker's
 *   redirects
 * - No WebGL2: headless Chrome draws xterm's WebGL2 canvas black, without it the app takes xterm's DOM renderer. WebGL 1
 *   stays for 3D plots
 * - Only the commands of `BROWSER_COMMAND_OPTIONS`, each with its own options; any other `-` argument is refused,
 *   since agent-browser reads global flags (`--session`, `--cdp`, `--state`) anywhere on the line
 * - `viewport` and `keyboard` are the tool's short names for agent-browser's `set viewport` and `keyboard type`
 * - Screenshots go to the review's screenshot directory under a name picked here, never into the worktree; JPEG as wide
 *   as the viewport: agent-browser's default of 1280 px until `viewport` changes it, which holds for the browser's life
 * - Pages are asked to hold their animations (`prefers-reduced-motion`): Chrome draws on the CPU here, and a page
 *   that animates nonstop costs several cores for the whole review
 * - Every run goes through `browserScope`: whichever command comes first starts the browser, which stays in its scope
 * - A command that failed on an element answers with the page as it is now (`withPageAfterFailure`)
 * - The tool (`src/actions/agent-tools.ts`) reads the values at each call; the factory sets them per review
 */
import { readdirSync, readFileSync } from "node:fs";
import { FAILURE_SNAPSHOT_ARGS, withPageAfterFailure } from "harness-bridge/failed-browser-command";
import type { ToolImage } from "harness-bridge/tools";
import { join } from "node:path";
import type { Exec } from "../base/run.ts";
import { browserScope } from "../base/spawn.ts";
import { AGENT_BROWSER } from "../pool/app-claims.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { AGENT_VALUE, type AgentValueName } from "../base/agent-values.ts";

/** On every call, not only the first: agent-browser starts Chrome on whichever command comes first. */
const CHROME_ARGS = [
  "--force-prefers-reduced-motion",
  "--disable-webgl2",
  // WebRTC would send UDP past the proxy of `onlyHostArgs`.
  "--webrtc-ip-handling-policy=disable_non_proxied_udp",
].join("\n");
/** Nothing listens there: what Chrome sends to this proxy goes nowhere. */
const DEAD_PROXY = "http://127.0.0.1:1";
/** Empty values override the user's config: a browser that agent-browser only attaches to has no network restriction. */
const NO_ATTACHED_BROWSER_ENV = { AGENT_BROWSER_CDP: "", AGENT_BROWSER_PROVIDER: "" };
const COMMAND_TIMEOUT_MS = 60_000;
const MAX_OUTPUT_CHARS = 20_000;

/** Every command the reviewer may run, with the options it may take. */
export const BROWSER_COMMAND_OPTIONS = {
  open: [],
  back: [],
  forward: [],
  reload: [],
  click: [],
  dblclick: [],
  fill: [],
  type: [],
  press: [],
  hover: [],
  focus: [],
  check: [],
  uncheck: [],
  select: ["--by"],
  scroll: [],
  scrollintoview: [],
  drag: [],
  viewport: [],
  keyboard: [],
  snapshot: ["-i", "--interactive", "-d", "--depth", "-s", "--selector"],
  console: ["--clear"],
  errors: ["--clear"],
  screenshot: ["--full"],
  // `--fn` is absent on purpose: it runs JavaScript in the page.
  wait: ["--text", "-t", "--url", "-u", "--load", "-l", "--state"],
} as const satisfies Record<string, readonly string[]>;
export type BrowserCommand = keyof typeof BROWSER_COMMAND_OPTIONS;
export const BROWSER_COMMANDS = Object.keys(BROWSER_COMMAND_OPTIONS) as BrowserCommand[];

export interface BrowserCall {
  command: BrowserCommand;
  args?: string[];
}

/** A tool call's input: one command, or `commands`. */
export type BrowserInput = Partial<BrowserCall> & { commands?: BrowserCall[] };

export interface BrowserResult {
  text: string;
  isError: boolean;
  images?: ToolImage[];
}

/** A checked command, in agent-browser's own form. */
interface PlannedCommand {
  name: BrowserCommand;
  /** The command as the caller wrote it, to tell the results of a list apart. */
  label: string;
  agentBrowserArgs: string[];
  /** Set for a screenshot, whose path is picked when it runs. */
  screenshotDirectory?: string;
}

/** Reads one agent value of the current review. */
export type ReviewValue = (name: AgentValueName) => string | undefined;

const refused = (message: string) => new FactoryError("refused", message);

function requiredReviewValue(value: ReviewValue, name: AgentValueName): string {
  const found = value(name);
  if (!found) throw new Error(`the review has a preview but no ${name}`);
  return found;
}

/** The first argument that is an option `command` does not take, or undefined. */
function refusedOption(command: BrowserCommand, args: readonly string[]): string | undefined {
  const allowed: readonly string[] = BROWSER_COMMAND_OPTIONS[command];
  return args.find((arg) => arg.startsWith("-") && !allowed.includes(arg.split("=")[0]));
}

/** `target` as an absolute URL of the preview's origin, the preview's own URL without one; refused for any other origin. */
function previewUrlOf(target: string | undefined, previewUrl: URL): string {
  if (target === undefined) return previewUrl.href;
  let resolved: URL;
  try {
    resolved = new URL(target, previewUrl);
  } catch {
    throw refused(`"${target}" is no URL or path`);
  }
  if (resolved.origin !== previewUrl.origin) throw refused(`open reaches only the preview's origin ${previewUrl.origin}, not ${resolved.origin}`);
  return resolved.href;
}

/** Has a locally started Chrome send everything but requests to `hostname` to a dead proxy, workers and IP addresses included. */
function onlyHostArgs(hostname: string): string[] {
  // Without `<-loopback>` Chrome reaches every loopback address past the proxy.
  const proxyBypass = `<-loopback>;${hostname}`;
  return ["--engine", "chrome", "--no-auto-connect", "--proxy", DEAD_PROXY, "--proxy-bypass", proxyBypass];
}

const isPixelCount = (text: string) => /^[1-9]\d*$/.test(text);

/** The next free screenshot path of the review's screenshot directory. */
function nextScreenshotPath(directory: string): string {
  const taken = readdirSync(directory).length;
  return join(directory, `screenshot-${taken + 1}.jpg`);
}

function requestedCalls({ command, args, commands }: BrowserInput): BrowserCall[] {
  if ((command === undefined) === (commands === undefined)) throw refused("pass exactly one of `command` and `commands`");
  if (command !== undefined) return [{ command, args }];
  if (args !== undefined) throw refused("with `commands`, each entry holds its own `args`");
  if (!Array.isArray(commands) || commands.length === 0) throw refused("`commands` must be a non-empty list");
  return commands;
}

/** The call as agent-browser runs it; refused when it would leave the preview. */
function plannedCommand(call: BrowserCall, previewUrl: URL, value: ReviewValue): PlannedCommand {
  const { command } = call;
  if (!Object.hasOwn(BROWSER_COMMAND_OPTIONS, command)) throw refused(`"${command}" is not allowed; allowed: ${BROWSER_COMMANDS.join(", ")}`);
  const args = call.args ?? [];
  const option = refusedOption(command, args);
  if (option !== undefined) {
    const allowed = BROWSER_COMMAND_OPTIONS[command];
    throw refused(`${command} takes no option "${option}"${allowed.length ? `; its options: ${allowed.join(", ")}` : ""}; a value starting with "-" is refused too`);
  }

  let agentBrowserArgs: string[] = [command, ...args];
  let screenshotDirectory: string | undefined;
  if (command === "open") {
    if (args.length > 1) throw refused("open takes at most one URL or path");
    agentBrowserArgs = [command, previewUrlOf(args[0], previewUrl)];
  } else if (command === "snapshot") {
    agentBrowserArgs = [command, "-c", ...args];
  } else if (command === "drag") {
    if (args.length !== 2) throw refused("drag takes a source and a target");
  } else if (command === "viewport") {
    if (args.length !== 2 || !args.every(isPixelCount)) throw refused("viewport takes a width and a height in whole CSS pixels");
    agentBrowserArgs = ["set", "viewport", ...args];
  } else if (command === "keyboard") {
    if (args.length !== 1) throw refused("keyboard takes the text to type as one argument");
    agentBrowserArgs = ["keyboard", "type", ...args];
  } else if (command === "screenshot") {
    if (args.some((arg) => arg !== "--full")) throw refused("screenshot takes only --full; the tool picks the path");
    screenshotDirectory = requiredReviewValue(value, AGENT_VALUE.reviewScreenshots);
  }
  return { name: command, label: [command, ...args].join(" "), agentBrowserArgs, screenshotDirectory };
}

/** Every call checked before any runs; in a list, a refusal names its command. */
function plannedCommands(calls: BrowserCall[], previewUrl: URL, value: ReviewValue): PlannedCommand[] {
  return calls.map((call, index) => {
    try {
      return plannedCommand(call, previewUrl, value);
    } catch (error) {
      if (calls.length === 1 || !(error instanceof FactoryError)) throw error;
      throw refused(`command ${index + 1} of ${calls.length} (${call.command}): ${error.message}; no command ran`);
    }
  });
}

type RunAgentBrowser = (...args: string[]) => ReturnType<Exec>;

/** One command's run: its answer and, for a screenshot taken, the image. */
async function runPlanned(planned: PlannedCommand, run: RunAgentBrowser, signal?: AbortSignal): Promise<{ text: string; isError: boolean; image?: ToolImage }> {
  const { name, agentBrowserArgs, screenshotDirectory } = planned;
  const screenshotPath = screenshotDirectory && nextScreenshotPath(screenshotDirectory);
  const result = await run("--max-output", String(MAX_OUTPUT_CHARS), ...agentBrowserArgs, ...(screenshotPath ? [screenshotPath] : []));
  const isError = result.exitCode !== 0;
  const output = result.output.trim().slice(-MAX_OUTPUT_CHARS);
  if (!isError && screenshotPath) {
    try {
      const image = { data: readFileSync(screenshotPath, "base64"), mimeType: "image/jpeg" };
      return { text: `Screenshot: ${screenshotPath}`, isError, image };
    } catch (error) {
      // Thrown, it would lose what the earlier commands of a list answered
      return { text: `agent-browser ${name} left no readable file: ${errorText(error)}`, isError: true };
    }
  }
  if (!isError) return { text: output || "done", isError };
  const readPage = async () => {
    if (signal?.aborted) return "";
    // Without --max-output, which would cut off the page's end; the helper caps it
    const page = await run(...FAILURE_SNAPSHOT_ARGS);
    return page.exitCode === 0 ? page.output : "";
  };
  return { text: await withPageAfterFailure(name, output || `agent-browser ${name} failed`, readPage), isError };
}

/** Runs a reviewer's browser call on the preview; refused before agent-browser runs when it would leave it. */
export async function runReviewBrowser(input: BrowserInput, value: ReviewValue, exec: Exec, cwd: string, signal?: AbortSignal): Promise<BrowserResult> {
  const previewUrlText = value(AGENT_VALUE.reviewPreviewUrl);
  if (!previewUrlText) throw refused("no app is claimed and no preview runs: claim an app with the `app` tool first; where `app` lists none, record the check as not checked");
  const previewUrl = new URL(previewUrlText);
  const session = requiredReviewValue(value, AGENT_VALUE.reviewBrowserSession);
  const commands = plannedCommands(requestedCalls(input), previewUrl, value);

  const run: RunAgentBrowser = (...browserCommand) => exec(browserScope([
    AGENT_BROWSER,
    "--session", session,
    ...onlyHostArgs(previewUrl.hostname),
    "--args", CHROME_ARGS,
    "--screenshot-format", "jpeg",
    ...browserCommand,
  ]), { cwd, env: NO_ATTACHED_BROWSER_ENV, timeoutMs: COMMAND_TIMEOUT_MS });

  const isList = commands.length > 1;
  const sections: string[] = [];
  const images: ToolImage[] = [];
  const answer = (isError: boolean): BrowserResult => ({ text: sections.join("\n\n"), isError, images });
  for (const [index, planned] of commands.entries()) {
    if (signal?.aborted) {
      sections.push(`Aborted: ${commands.length - index} of ${commands.length} commands did not run`);
      return answer(true);
    }
    const { text, isError, image } = await runPlanned(planned, run, signal);
    sections.push(isList ? `$ ${planned.label}\n${text}` : text);
    if (image) images.push(image);
    if (!isError) continue;
    if (isList) {
      const isLast = index === commands.length - 1;
      sections.push(`Failed: command ${index + 1} of ${commands.length} (${planned.label})${isLast ? "" : "; the later commands did not run"}`);
    }
    return answer(true);
  }
  return answer(false);
}
