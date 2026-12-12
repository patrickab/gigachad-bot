/**
 * `repo-map visualize [<repo-path>] [--no-open] [--port <n>] [--export <dir>]`: the viewer of the contract repo-map-visualize.
 *
 * - Without --export: serves the viewer, prints its URL once it listens, opens the default browser unless --no-open,
 *   and resolves 0 once SIGINT or SIGTERM stopped it, so the process ends by itself
 * - --export <dir>: writes the static copy, prints the path of its index.html; no server, no browser
 * - The browser is started without a shell (the URL is an argument); a launch that fails is ignored
 * - A flag's value never starts with "-" (that is the next flag, a usage error)
 * - Usage errors exit 2; a failure rejects and ts/cli.ts reports it (exit 1)
 * - Loaded only by ts/cli.ts through dynamic import(), so no other subcommand and no API call loads the viewer
 */
import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { loadViewerAssets } from "../visualize/assets.ts";
import { exportViewer } from "../visualize/export.ts";
import { startViewer } from "../visualize/server.ts";

const USAGE = "usage: repo-map visualize [<repo-path>] [--no-open] [--port <n>] [--export <dir>]";
const DEFAULT_PORT = 4321;
const MIN_PORT = 1024;
const MAX_PORT = 65535;
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;
const STOP_SIGNALS = ["SIGINT", "SIGTERM"] as const;

interface VisualizeOptions {
  repositoryDir: string;
  isBrowserOpened: boolean;
  port: number;
  exportDir: string | null;
}

function isValidPort(port: number): boolean {
  return Number.isInteger(port) && port >= MIN_PORT && port <= MAX_PORT;
}

/** The options `args` give, or null for a usage error. */
function parseArguments(args: readonly string[]): VisualizeOptions | null {
  const positionals: string[] = [];
  let isBrowserOpened = true;
  let port = DEFAULT_PORT;
  let exportDir: string | null = null;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!;
    const isValueFlag = arg === "--port" || arg === "--export";
    const value = isValueFlag ? args[++index] : undefined;
    // A following flag is no value: `--export --no-open` must not export to a directory named "--no-open"
    const isValueMissing = value === undefined || value.startsWith("-");
    if (isValueFlag && isValueMissing) return null;
    if (arg === "--no-open") isBrowserOpened = false;
    else if (arg === "--port") {
      port = /^\d+$/.test(value!) ? Number(value) : Number.NaN;
      if (!isValidPort(port)) return null;
    } else if (arg === "--export") exportDir = value!;
    else if (arg.startsWith("-")) return null;
    else positionals.push(arg);
  }
  if (positionals.length > 1) return null;
  const [repositoryDir = process.cwd()] = positionals;
  return { repositoryDir, isBrowserOpened, port, exportDir };
}

/** Open `url` in the default browser, without a shell; a failing launch is ignored. */
function openBrowser(url: string): void {
  const [command, commandArgs]: [string, string[]] =
    process.platform === "darwin"
      ? ["open", [url]]
      : process.platform === "win32"
        ? ["cmd", ["/c", "start", "", url]]
        : ["xdg-open", [url]];
  const launcher = spawn(command, commandArgs, { stdio: "ignore", detached: true });
  launcher.on("error", () => {});
  launcher.unref();
}

/** Resolve once the process received SIGINT or SIGTERM. */
function untilStopSignal(): Promise<void> {
  return new Promise((resolveSignal) => {
    const onSignal = (): void => {
      for (const signal of STOP_SIGNALS) process.off(signal, onSignal);
      resolveSignal();
    };
    for (const signal of STOP_SIGNALS) process.on(signal, onSignal);
  });
}

async function writeStaticCopy(repositoryDir: string, exportDir: string): Promise<void> {
  const outputDir = resolve(exportDir);
  await exportViewer({ repositoryDir, outputDir, assets: await loadViewerAssets() });
  process.stdout.write(`${resolve(outputDir, "index.html")}\n`);
}

async function serveUntilStopped(options: VisualizeOptions): Promise<void> {
  const stopSignal = untilStopSignal();
  const assets = await loadViewerAssets();
  const viewer = await startViewer({ repositoryDir: options.repositoryDir, port: options.port, assets });
  process.stdout.write(`${viewer.url}\n`);
  if (options.isBrowserOpened) openBrowser(viewer.url);
  await stopSignal;
  await viewer.stop();
}

export async function run(args: readonly string[]): Promise<number> {
  const options = parseArguments(args);
  if (options === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  if (options.exportDir !== null) await writeStaticCopy(options.repositoryDir, options.exportDir);
  else await serveUntilStopped(options);
  return EXIT_SUCCESS;
}
