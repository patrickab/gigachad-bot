/**
 * `repo-map [<name>|<path>]`: serves the map viewer over every known repository until SIGINT or SIGTERM, or with
 * `--export` writes a static copy. It opens a browser only for a loopback bind outside SSH and without `--no-open`.
 */
import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { loadViewerAssets } from "../visualize/assets.ts";
import { exportViewer } from "../visualize/export.ts";
import { isValidAllowedHost, startViewer } from "../visualize/server.ts";
import { resolveRepositoryArgument } from "./repository.ts";

const USAGE =
  "usage: repo-map [<name>|<path>] [--no-open] [--port <n>] [--host <address>] [--allow-host <name>]... [--export <dir>]";
const VALUE_FLAGS = ["--port", "--host", "--allow-host", "--export"];
const DEFAULT_PORT = 4321;
const MIN_PORT = 1024;
const MAX_PORT = 65535;
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;
const STOP_SIGNALS = ["SIGINT", "SIGTERM"] as const;

interface VisualizeOptions {
  /** A name or a path; null for the start page. */
  repositoryArgument: string | null;
  isBrowserOpened: boolean;
  port: number;
  /** The address to bind; undefined for the server's default. */
  host: string | undefined;
  /** Host names the server answers besides its own. */
  allowedHosts: string[];
  exportDir: string | null;
}

function isValidPort(port: number): boolean {
  return Number.isInteger(port) && port >= MIN_PORT && port <= MAX_PORT;
}

/** Null for a usage error. */
function parseArguments(args: readonly string[]): VisualizeOptions | null {
  const positionals: string[] = [];
  let isBrowserOpened = true;
  let port = DEFAULT_PORT;
  let host: string | undefined;
  const allowedHosts: string[] = [];
  let exportDir: string | null = null;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!;
    const isValueFlag = VALUE_FLAGS.includes(arg);
    const value = isValueFlag ? args[++index] : undefined;
    // A following flag is no value: `--export --no-open` must not export to a directory named "--no-open"
    const isValueMissing = value === undefined || value.startsWith("-");
    if (isValueFlag && isValueMissing) return null;
    if (arg === "--no-open") isBrowserOpened = false;
    else if (arg === "--port") {
      port = /^\d+$/.test(value!) ? Number(value) : Number.NaN;
      if (!isValidPort(port)) return null;
    } else if (arg === "--host") host = value!;
    else if (arg === "--allow-host") {
      if (!isValidAllowedHost(value!)) return null;
      allowedHosts.push(value!);
    } else if (arg === "--export") exportDir = value!;
    else if (arg.startsWith("-")) return null;
    else positionals.push(arg);
  }
  if (positionals.length > 1) return null;
  const [repositoryArgument = null] = positionals;
  return { repositoryArgument, isBrowserOpened, port, host, allowedHosts, exportDir };
}

// Without a shell: the URL stays one argument. A failing launch is ignored.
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

function isSshSession(): boolean {
  return process.env.SSH_CONNECTION !== undefined || process.env.SSH_TTY !== undefined;
}

function untilStopSignal(): Promise<void> {
  return new Promise((resolveSignal) => {
    const onSignal = (): void => {
      for (const signal of STOP_SIGNALS) process.off(signal, onSignal);
      resolveSignal();
    };
    for (const signal of STOP_SIGNALS) process.on(signal, onSignal);
  });
}

async function writeStaticCopy(repository: string | null, exportDir: string): Promise<void> {
  const outputDir = resolve(exportDir);
  await exportViewer({ repository, outputDir, assets: await loadViewerAssets() });
  process.stdout.write(`${resolve(outputDir, "index.html")}\n`);
}

async function serveUntilStopped(repository: string | null, options: VisualizeOptions): Promise<void> {
  const stopSignal = untilStopSignal();
  const assets = await loadViewerAssets();
  const viewer = await startViewer({ port: options.port, host: options.host, allowedHosts: options.allowedHosts, assets });
  const openedUrl = repository === null ? viewer.url : `${viewer.url}#/${encodeURIComponent(repository)}`;
  if (!viewer.isLoopback) {
    process.stdout.write(`the map is readable by every machine that can reach ${options.host}\n`);
  }
  process.stdout.write(`${openedUrl}\n`);
  // The browser would open on this machine, where a remote or SSH user does not look
  const isBrowserOpened = options.isBrowserOpened && viewer.isLoopback && !isSshSession();
  if (isBrowserOpened) openBrowser(openedUrl);
  await stopSignal;
  await viewer.stop();
}

export async function run(args: readonly string[]): Promise<number> {
  const options = parseArguments(args);
  if (options === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { repositoryArgument } = options;
  const repository = repositoryArgument === null ? null : (await resolveRepositoryArgument(repositoryArgument)).store;
  if (options.exportDir !== null) await writeStaticCopy(repository, options.exportDir);
  else await serveUntilStopped(repository, options);
  return EXIT_SUCCESS;
}
