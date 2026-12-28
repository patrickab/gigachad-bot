// Where a Pi service keeps its files inside its state dir, and where its unix socket lies.
import { createHash } from "node:crypto";
import { isAbsolute, join, relative, resolve } from "node:path";

/** Linux allows 107 bytes plus the terminating NUL, macOS 103: stay below both. */
const MAX_SOCKET_PATH_BYTES = 100;
/** Not `os.tmpdir()`: every process has to derive the same path, whatever its `TMPDIR`. */
const SHORT_SOCKET_DIRECTORY = "/tmp";
const SOCKET_HASH_LENGTH = 24;

export type ServicePaths = {
  stateDir: string;
  socket: string;
  /** The service process's stdout and stderr. */
  log: string;
  /** The durable event log. */
  events: string;
  /** The mtimes of the service's own last writes to session files. */
  ownWrites: string;
};

export function defaultStateDir(agentDir: string): string {
  return join(resolve(agentDir), "harness-bridge");
}

export function defaultSessionsDir(agentDir: string): string {
  return join(resolve(agentDir), "sessions");
}

export function servicePaths(stateDir: string): ServicePaths {
  const resolvedStateDir = resolve(stateDir);
  return {
    stateDir: resolvedStateDir,
    socket: socketPath(resolvedStateDir),
    log: join(resolvedStateDir, "service.log"),
    events: join(resolvedStateDir, "events"),
    ownWrites: join(resolvedStateDir, "own-writes.json"),
  };
}

/** Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). */
export function isInside(path: string, directory: string): boolean {
  const relativePath = relative(directory, path);
  const isOutside = relativePath === ".." || relativePath.startsWith("../") || isAbsolute(relativePath);
  return !isOutside;
}

function socketPath(resolvedStateDir: string): string {
  const socketInStateDir = join(resolvedStateDir, "service.sock");
  if (Buffer.byteLength(socketInStateDir) <= MAX_SOCKET_PATH_BYTES) return socketInStateDir;
  const stateDirHash = createHash("sha256").update(resolvedStateDir).digest("hex").slice(0, SOCKET_HASH_LENGTH);
  return join(SHORT_SOCKET_DIRECTORY, `harness-bridge-pi-${stateDirHash}.sock`);
}
