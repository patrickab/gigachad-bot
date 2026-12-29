/**
 * `repo-map [<name>|<path>]`: serves the map viewer over every known repository until SIGINT or SIGTERM, or with
 * `--export` writes a static copy. It opens a browser only for a loopback bind outside SSH and without `--no-open`.
 */
import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { loadViewerAssets } from "../visualize/assets.ts";
import { exportViewer } from "../visualize/export.ts";
import { isValidAllowedHost, startViewer } from "../visualize/server.ts";
import { resolveRepositoryArgument } from "./repository.ts";

const USAGE =
  "usage: repo-map [<name>|<path>] [--no-open] [--port <n>] [--host <address>] [--allow-host <name>]... [--export <dir>]";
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

function parsePort(value: string | undefined): number {
  if (value === undefined) return DEFAULT_PORT;
  const port = Number(value);
  const isValidPort = /^\d+$/.test(value) && port >= MIN_PORT && port <= MAX_PORT;
  if (!isValidPort) throw new Error(`--port must be a whole number from ${MIN_PORT} to ${MAX_PORT}, got ${JSON.stringify(value)}`);
  return port;
}

function parseAllowedHost(value: string): string {
  if (!isValidAllowedHost(value)) throw new Error(`--allow-host must be a host name without scheme or port, got ${JSON.stringify(value)}`);
  return value;
}

function parseArguments(args: readonly string[]): VisualizeOptions {
  // parseArgs would take a lone dash as a repository or a value
  if (args.includes("-")) throw new Error('unknown argument "-"');
  const { values, positionals } = parseArgs({
    args: [...args],
    options: {
      "no-open": { type: "boolean", default: false },
      port: { type: "string" },
      host: { type: "string" },
      "allow-host": { type: "string", multiple: true, default: [] },
      export: { type: "string" },
    },
    allowPositionals: true,
  });
  if (positionals.length > 1) throw new Error(`expected at most one repository, got ${positionals.length}`);
  return {
    repositoryArgument: positionals[0] ?? null,
    isBrowserOpened: !values["no-open"],
    port: parsePort(values.port),
    host: values.host,
    allowedHosts: values["allow-host"].map(parseAllowedHost),
    exportDir: values.export ?? null,
  };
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
  let options: VisualizeOptions;
  try {
    options = parseArguments(args);
  } catch (error) {
    process.stderr.write(`repo-map: ${(error as Error).message}\n${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { repositoryArgument } = options;
  const repository = repositoryArgument === null ? null : (await resolveRepositoryArgument(repositoryArgument)).store;
  if (options.exportDir !== null) await writeStaticCopy(repository, options.exportDir);
  else await serveUntilStopped(repository, options);
  return EXIT_SUCCESS;
}
