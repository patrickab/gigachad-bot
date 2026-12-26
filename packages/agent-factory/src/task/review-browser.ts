/**
 * The reviewer's browser on the running preview: the values a review with a ready preview gets, the one
 * agent-browser command a `browser` tool call runs. `pool/app-claims.ts` closes the browser.
 * - A call reaches only the preview: every run carries the review's `--session` and the preview host as
 *   `--allowed-domains`; `open` takes only a URL of the preview's origin or a path resolved against it
 * - Only the commands of `BROWSER_COMMAND_OPTIONS`, each with its own options; any other `-` argument is refused,
 *   since agent-browser reads global flags (`--session`, `--cdp`, `--state`) anywhere on the line
 * - Screenshots go to the review's screenshot directory under a name picked here, never into the worktree; JPEG at
 *   agent-browser's default viewport width of 1280 px, which no allowed command changes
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
const CHROME_ARGS = "--force-prefers-reduced-motion";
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

/** The next free screenshot path of the review's screenshot directory. */
function nextScreenshotPath(directory: string): string {
  const taken = readdirSync(directory).length;
  return join(directory, `screenshot-${taken + 1}.jpg`);
}

/** Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. */
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }> {
<<<<<<< 43ddbd96e3de0b702bbbd75d5633d9ca032d552a
  const previewUrlText = value(AGENT_VALUE.reviewPreviewUrl);
  if (!previewUrlText) throw refused("no preview runs for this review");
=======
  const previewUrlText = value(REVIEW_PREVIEW_URL_VALUE);
  if (!previewUrlText) throw refused("no app is claimed and no preview runs: claim an app with the `app` tool first; where `app` lists none, record the check as not checked");
>>>>>>> 2d705afd1e9410aac48ccc916b0de776ff781341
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

  let commandArgs = args;
  let screenshotPath: string | undefined;
  if (command === "open") {
    if (args.length > 1) throw refused("open takes at most one URL or path");
    commandArgs = [previewUrlOf(args[0], previewUrl)];
  } else if (command === "snapshot") {
    commandArgs = ["-c", ...args];
  } else if (command === "screenshot") {
    if (args.some((arg) => arg !== "--full")) throw refused("screenshot takes only --full; the tool picks the path");
    screenshotPath = nextScreenshotPath(requiredReviewValue(value, AGENT_VALUE.reviewScreenshots));
    commandArgs = [...args, screenshotPath];
  }

  const run = (...browserCommand: string[]) => exec(browserScope([
    AGENT_BROWSER,
    "--session", session,
    "--allowed-domains", previewUrl.hostname,
    "--args", CHROME_ARGS,
    "--screenshot-format", "jpeg",
    ...browserCommand,
  ]), { cwd, timeoutMs: COMMAND_TIMEOUT_MS });
  const result = await run("--max-output", String(MAX_OUTPUT_CHARS), command, ...commandArgs);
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
