/**
 * The machine seam (M23): every machine-local action of pi-host goes through one `Host`.
 *
 * - Consumes: nothing; `LocalHost` (`./local/index.ts`) implements it for this machine
 * - Provides: `Host`, the data types its operations take and return, `PiChild`, `Profile`
 *
 * Operations (fixed list, no generic exec or file read):
 * - `piVersion`: version the machine's Pi binary reports
 * - `spawn`: start a `pi --mode rpc` child for a profile through its spawn strategy (the Pi binary, or an AiB container
 *   for `sandboxed`, D5)
 * - `spawnSetup`: digest of what shapes a `coding` child in a cwd, so a spare child started earlier can be checked
 * - `lockSession` / `unlockSession`: the M1 lock on a session file
 * - `isDirectory`: check a working directory before the per-cwd operations
 * - `listSessions`, `sessionMeta`, `findSession`: session listing per cwd or across all cwds, header and entry
 *   metadata, lookup by id. Factory task sessions have a root of their own, never listed, found by id
 * - `moveSession`: archive or restore a session file and its sidecar
 * - `deleteSession`: remove a session file and its sidecar
 * - `deleteTurn`: rewrite a session file without one turn (or without it and everything after it), under its lock
 * - `forkSession`: write a new session file holding one branch of another (D11, Pi's fork and clone)
 * - `readState` / `writeState`: the private state sidecar (M19, M20)
 * - `listFiles`: `@` completion candidates of a cwd (M7)
 * - `searchSessions`: full-text search over live session transcripts, factory tasks left out (M24)
 * - `watchSessions`: changed session files of the live root and changed files of the factory's data and brainstorm logs of the memory stores, debounced (M25)
 *
 * Inputs and outputs are plain serializable data, so a future `RemoteHost` proxies each operation over a link.
 * Two exceptions: `PiChild`, a narrow stdio stream type a transport can carry as a byte pipe, and the
 * `watchSessions` listener, a stream of plain `string[]` messages a transport carries as frames.
 */

/**
 * `coding`: the user's Pi; `document`: the user's Pi with a workbench chat's prompt, restricted on request (D4, D9,
 * `supervisor/profiles.ts`);
 * `sandboxed`: `coding` arguments in an Agents-in-a-box container that reaches models only through the gateway (C5).
 */
export type Profile = "coding" | "document" | "sandboxed";
export const PROFILES: readonly Profile[] = ["coding", "document", "sandboxed"];

export type SpawnRequest = {
  profile: Profile;
  cwd: string;
  /** Arguments after the binary, starting with `--mode rpc`. */
  piArgs: string[];
};

/** A Pi child's stdio, exit and signals; a `Bun.Subprocess` locally, a proxied pipe remotely. */
export interface PiChild {
  readonly stdin: { write(data: string): unknown; flush(): unknown; end(): unknown };
  readonly stdout: AsyncIterable<Uint8Array>;
  readonly stderr: AsyncIterable<Uint8Array>;
  readonly exited: Promise<number>;
  kill(signal: "SIGTERM" | "SIGKILL"): void;
}

/** A session file's entries (pi's `session-format.md` lines after the header) in append order, the last one the leaf. */
export type SessionEntries = { entries: Record<string, unknown>[]; leafId: string | null };

/** A Pi process outside pi-host that holds a session; `running`: it is in a turn, undefined when its marker does not say (an older Pi). */
export type SessionHolder = { pid: number; running: boolean | undefined };
/** How a take-over ended: no holder, holder gone, or why it stays (`running` a turn, `unknown` state, still `alive`). */
export type EndHolderOutcome = "none" | "ended" | "running" | "unknown" | "alive";

/** A held lock is addressed by `lockId`; `busy` when another holder has the file. */
export type LockResult = { ok: true; lockId: string } | { ok: false; error: "busy" | "missing" };

/**
 * A factory task's state as its session file last recorded it (a `factory-state` custom entry, `at` its timestamp).
 * `state` is the factory's, unchecked: the factory owns the list of states.
 */
export type FactoryState = { state: string; round: number; reason: string; at: string };

/** What a session file says about itself plus where it lives. */
export type SessionMeta = {
  sessionId: string;
  /** Absolute path as listed. */
  sessionPath: string;
  /** `sessionPath` with symlinks resolved, the key live sessions are deduplicated by. */
  realPath: string;
  cwd: string;
  createdAt: string;
  modifiedAt: string;
  /** The session's name (Pi's last `session_info` entry: `/name` or an extension), absent when it has none. */
  name?: string;
  firstMessage: string;
  messageCount: number;
  /** Context size after the last answer, 0 before one. */
  tokens: number;
  parentSession?: string;
  archived: boolean;
  /** Present when the session is a factory task: its last `factory-state` entry in file order. */
  factory?: FactoryState;
  /** Present when the session is a factory wave reviewer's (under `factory/waves/<id>.reviews/`): the factory owns it. */
  waveReviewer?: true;
  /** What the session's models used, present once one answered: see `SessionUsage`. */
  usage?: SessionUsage;
  /** The session's last answer that read or wrote a prompt cache, see `LastCache`. */
  lastCache?: LastCache;
};

/**
 * When the last answer that used a prompt cache ended (ISO) and through which Pi API. `written`: the lifetime the latest
 * cache write asked for, as far as Pi recorded it (`cacheWrite1h`, Anthropic and Bedrock): `long` for a 1 h write, `short`
 * for a write without one; absent when no answer wrote a cache.
 */
export type LastCache = { at: string; api: string; written?: "long" | "short" };

/**
 * Tokens and dollars of a session's assistant answers plus the reviews a factory task recorded (`factory-review`, run
 * in a child of its own). `input` counts cache reads and writes too: everything the models read.
 */
export type SessionUsage = { input: number; output: number; cost: number };

/** `profile` marks the profile a session was started with (G5); absent means `coding`. */
/** `cacheRetention`: Pi's `PI_CACHE_RETENTION` when pi-host last started the session, absent for Pi's default (`short`). */
export type PrivateState = { revision: number; pinned: boolean; data: Record<string, unknown>; profile?: Profile; cacheRetention?: string };

export type MoveResult = { ok: true; path: string } | { ok: false; error: "locked" | "exists" | "not_in_root" | "not_found" | "factory" };

export type DeleteResult = { ok: true } | { ok: false; error: "locked" | "not_found" };

/**
 * Remove the turn of the user prompt `entryId` (`turn`) or it and everything after it (`end`, an edit). `dryRun` answers
 * the refusals without the lock and without writing.
 */
export type DeleteTurnRequest = { sessionPath: string; entryId: string; through: "turn" | "end"; dryRun?: boolean };

/**
 * `removedMedia`: content hashes of the range's tool images that neither a surviving entry nor another session file of
 * the same cwd holds, for the media store and the backend's thumbnails to drop. `notRemoved`, only when a cleanup after
 * the rewrite failed: the pastes (`.pi/pastes/...`) and media hashes that could not be removed.
 * Refusals: `not_found` no session file, `unknown` no such entry, `not_prompt` / `off_branch` / `compacted` as
 * `removeTurn` (`local/turns.ts`), `locked` another holder has the file, `changed` it changed between read and rename.
 */
export type DeleteTurnResult =
  | { ok: true; removedEntries: number; removedMedia: string[]; notRemoved?: string[] }
  | { ok: false; error: "not_found" | "unknown" | "not_prompt" | "off_branch" | "compacted" | "locked" | "changed" };

/** The entry a fork ends at (inclusive) in a source session file; the source's leaf makes a clone. */
export type ForkRequest = { sessionPath: string; entryId: string };

/** Path of the new session file, or why there is none (`not_found`: no source session, `no_entry`: no such entry). */
export type ForkResult = { ok: true; path: string } | { ok: false; error: "not_found" | "no_entry" };

/** One session matching a search: where the best hit sits and the text around it. */
export type SearchMatch = {
  sessionPath: string;
  /** Id of the entry holding the hit, empty when the file has no entry ids. */
  entryId: string;
  snippet: string;
  /** The session's best hits (a few), each addressed by entry and ordinal. */
  matches: SessionMatch[];
  score: number;
};

/** One hit in a session: the `ordinal`th match (text order) in the entry's user or assistant text, with the text around it. */
export type SessionMatch = {
  entryId: string;
  ordinal: number;
  /** 1 exact word or phrase down to 0.3 for two typos. */
  quality: number;
  before: string;
  match: string;
  after: string;
};

/** A session's best hits and how many it has in all. */
export type SessionMatchPage = { matches: SessionMatch[]; total: number };

export interface Host {
  /** Machine id in every `SessionInfo`, `local` for this machine. */
  readonly machine: string;
  piVersion(): Promise<string>;
  spawn(request: SpawnRequest): Promise<PiChild>;
  /**
   * Opaque digest of every input shaping a `coding` child started in `cwd` (Pi version, extensions, system-prompt
   * files): equal digests mean a child started earlier serves a new session there.
   */
  spawnSetup(cwd: string): Promise<string>;
  lockSession(sessionPath: string): Promise<LockResult>;
  unlockSession(lockId: string): Promise<void>;
  /** The live process another Pi holds `sessionPath` with (its holder marker), undefined when none does. Stale markers are removed. */
  sessionHolder(sessionPath: string): Promise<SessionHolder | undefined>;
  /** Ends the idle Pi process that holds `sessionPath` and waits up to `timeoutMs` for it to go; a holder in a turn stays. */
  endSessionHolder(sessionPath: string, timeoutMs: number): Promise<EndHolderOutcome>;
  isDirectory(path: string): Promise<boolean>;
  /** Sessions whose header cwd is `cwd` (every cwd when null), newest first; never one of the factory root. */
  listSessions(cwd: string | null, archived: boolean): Promise<SessionMeta[]>;
  /** Undefined when the file is missing or not a Pi session. */
  sessionMeta(sessionPath: string): Promise<SessionMeta | undefined>;
  /** Path of the session with Pi id `sessionId` in any root, live root first. */
  findSession(sessionId: string): Promise<string | undefined>;
  /** Every entry of the session file in append order, the last one the leaf; empty when the file is unreadable. */
  readEntries(sessionPath: string): Promise<SessionEntries>;
  /** Move between the live and archive roots under the session's lock; a factory-root session is refused (`factory`). */
  moveSession(sessionPath: string, toArchive: boolean): Promise<MoveResult>;
  /** Remove the session file and its sidecar under the session's lock. */
  deleteSession(sessionPath: string): Promise<DeleteResult>;
  /**
   * Rewrite the session file without a turn under the session's lock: a temp file in the same folder, then a rename,
   * so a crash leaves the old or the new file. The caches derived from the file forget it, the range's `.pi/pastes`
   * files no surviving entry and no other session file of the cwd mentions are removed. The caller stops the child first.
   */
  deleteTurn(request: DeleteTurnRequest): Promise<DeleteTurnResult>;
  /**
   * New session in the live root of the source's cwd: new id, `parentSession` = source path, the entries from the
   * root to `entryId`. The source file stays unchanged.
   */
  forkSession(request: ForkRequest): Promise<ForkResult>;
  /** Defaults when there is no sidecar; other read errors throw. */
  readState(sessionPath: string): Promise<PrivateState>;
  writeState(sessionPath: string, state: PrivateState): Promise<void>;
  /** Relative paths of the cwd's candidate files. */
  listFiles(cwd: string): Promise<string[]>;
  /**
   * Live sessions whose transcript (user and assistant text) matches `query`, best first, newest first on ties. Factory
   * tasks (a `factory` state, or a file in the factory root) are left out.
   */
  searchSessions(query: string, limit: number): Promise<SearchMatch[]>;
  /** The best `limit` hits of one session's transcript for `query`, best first; undefined when the file is unreadable. */
  sessionMatches(sessionPath: string, query: string, limit: number): Promise<SessionMatchPage | undefined>;
  /**
   * Call `onChange` with the session files changed in the live root and the session and task record files changed in
   * the factory's data (`<agent dir>/factory/`) and the brainstorm logs of the memory stores
   * (`<memory-store root>/<repo>/brainstorm/run/*.jsonl`), at most once per debounce window; an empty list means the changed
   * files are unknown (the watch overflowed). Returns the function that stops watching.
   */
  watchSessions(onChange: (sessionPaths: string[]) => void): () => void;
}
