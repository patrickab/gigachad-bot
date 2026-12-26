// Where a Pi service keeps its state inside its `stateDir`, and where its unix socket lies.
// - Default `stateDir`: `<agentDir>/harness-bridge`, beside Pi's own `sessions/`, never inside it
// - Default sessions dir: Pi's own `<agentDir>/sessions`
// - Socket: `<stateDir>/service.sock` while that path fits a unix socket address; a longer one is replaced by
//   `/tmp/harness-bridge-pi-<hash of the resolved stateDir>.sock`, so every process derives the same path from the same
//   `stateDir` (a fixed directory rather than `os.tmpdir()`, since consumers may differ in `TMPDIR`)
// - `isInside` decides by path whether one lies inside a directory: the entry and the catalogue keep `stateDir` out of
//   Pi's sessions directory with it, the catalogue its session files in
// Pure: no file is touched here.
import { createHash } from "node:crypto";
import { isAbsolute, join, relative, resolve } from "node:path";

/** Linux allows 107 bytes plus the terminating NUL, macOS 103: stay below both. */
const MAX_SOCKET_PATH_BYTES = 100;
const SHORT_SOCKET_DIRECTORY = "/tmp";
const SOCKET_HASH_LENGTH = 24;

export type ServicePaths = {
  stateDir: string;
  socket: string;
  /** The service process's stdout and stderr. */
  log: string;
  /** The durable event log (`service/eventLog.ts`). */
  events: string;
  /** The mtimes of the service's own last writes to session files (`service/writerLock.ts`). */
  ownWrites: string;
};

/** The state dir a Pi service uses for `agentDir` when the consumer names none. */
export function defaultStateDir(agentDir: string): string {
  return join(resolve(agentDir), "harness-bridge");
}

/** The directory of the session files a Pi service serves for `agentDir` when the consumer names none: Pi's own. */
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
