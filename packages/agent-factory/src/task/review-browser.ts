/**
 * The reviewer's browser on the running preview: the values a review with a ready preview gets, the one
 * agent-browser command a `browser` tool call runs. `pool/app-claims.ts` closes the browser.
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
import { readdirSync } from "node:fs";
import { FAILURE_SNAPSHOT_ARGS, withPageAfterFailure } from "harness-bridge/failed-browser-command";
import { join } from "node:path";
import type { Exec } from "../base/run.ts";
import { browserScope } from "../base/spawn.ts";
import { AGENT_BROWSER } from "../pool/app-claims.ts";
import { FactoryError } from "../base/util.ts";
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

/** Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. */
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }> {
  const previewUrlText = value(AGENT_VALUE.reviewPreviewUrl);
  if (!previewUrlText) throw refused("no app is claimed and no preview runs: claim an app with the `app` tool first; where `app` lists none, record the check as not checked");
  const previewUrl = new URL(previewUrlText);
  const session = requiredReviewValue(value, AGENT_VALUE.reviewBrowserSession);
  const { command } = call;
  if (!Object.hasOwn(BROWSER_COMMAND_OPTIONS, command)) throw refused(`"${command}" is not allowed; allowed: ${BROWSER_COMMANDS.join(", ")}`);
  const args = call.args ?? [];
  const option = refusedOption(command, args);
  if (option !== undefined) {
    const allowed = BROWSER_COMMAND_OPTIONS[command];
    throw refused(`${command} takes no option "${option}"${allowed.length ? `; its options: ${allowed.join(", ")}` : ""}; a value starting with "-" is refused too`);
  }

  let agentBrowserCommand: string[] = [command, ...args];
  let screenshotPath: string | undefined;
  if (command === "open") {
    if (args.length > 1) throw refused("open takes at most one URL or path");
    agentBrowserCommand = [command, previewUrlOf(args[0], previewUrl)];
  } else if (command === "snapshot") {
    agentBrowserCommand = [command, "-c", ...args];
  } else if (command === "drag") {
    if (args.length !== 2) throw refused("drag takes a source and a target");
  } else if (command === "viewport") {
    if (args.length !== 2 || !args.every(isPixelCount)) throw refused("viewport takes a width and a height in whole CSS pixels");
    agentBrowserCommand = ["set", "viewport", ...args];
  } else if (command === "keyboard") {
    if (args.length !== 1) throw refused("keyboard takes the text to type as one argument");
    agentBrowserCommand = ["keyboard", "type", ...args];
  } else if (command === "screenshot") {
    if (args.some((arg) => arg !== "--full")) throw refused("screenshot takes only --full; the tool picks the path");
    screenshotPath = nextScreenshotPath(requiredReviewValue(value, AGENT_VALUE.reviewScreenshots));
    agentBrowserCommand = [command, ...args, screenshotPath];
  }

  const run = (...browserCommand: string[]) => exec(browserScope([
    AGENT_BROWSER,
    "--session", session,
    ...onlyHostArgs(previewUrl.hostname),
    "--args", CHROME_ARGS,
    "--screenshot-format", "jpeg",
    ...browserCommand,
  ]), { cwd, env: NO_ATTACHED_BROWSER_ENV, timeoutMs: COMMAND_TIMEOUT_MS });
  const result = await run("--max-output", String(MAX_OUTPUT_CHARS), ...agentBrowserCommand);
  const isError = result.exitCode !== 0;
  const output = result.output.trim().slice(-MAX_OUTPUT_CHARS);
  const text = screenshotPath !== undefined && !isError ? `Screenshot: ${screenshotPath}` : output;
  if (!isError) return { text: text || "done", isError };
  const readPage = async () => {
    // Without --max-output, which would cut off the page's end; the helper caps it
    const page = await run(...FAILURE_SNAPSHOT_ARGS);
    return page.exitCode === 0 ? page.output : "";
  };
  return { text: await withPageAfterFailure(command, text || `agent-browser ${command} failed`, readPage), isError };
}
