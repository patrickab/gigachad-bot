// Pi's store of MCP logins, `mcp-auth.json` in the user's agent dir, shared with every Pi of that dir.
// - Follows Pi's own access to it (`McpOAuthCredentialStore`, which Pi does not export): the same keys, the same lock
//   around each read and write, and per login the same lock around a renewal. So a Pi in a terminal and gigachad neither
//   lose each other's entries nor renew a login at once.
// - Invariant: whatever replaces or removes a login holds its renewal lock, else a renewal under way would write the old
//   login back.
// - Older Pi versions kept a login by its URL alone. Those entries are left as they are: which server they belong to is
//   decided by the Pi that first loads them.
// - Trap: a parse error quotes the file, so it never leaves this module.
// Works with `connectorLogins.ts`, its only user. `proper-lockfile` and Pi's MCP package load with the first use.
/// <reference path="./properLockfile.d.ts" />
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { McpOAuthServerStore, McpOAuthState } from "@earendil-works/pi-mcp/oauth";
import { EngineError, type ConnectorConnection } from "harness-bridge";

import { isPlainObject } from "../values";

/** Where a login belongs: the part of a connector's connection that an `McpServer` has too. */
export type LoginTarget = { url: string } | { command: string; args: string[]; env?: Record<string, string> };

type LoginStates = Record<string, McpOAuthState>;

const FILE_LOCK_RETRIES = { retries: 250, factor: 1, minTimeout: 20, maxTimeout: 20 };
/** Pi's own values: a renewal lock is waited for longer than an abandoned one lives. */
const RENEWAL_LOCK_STALE_MS = 20_000;
const RENEWAL_LOCK_RETRIES = { retries: 250, factor: 1, minTimeout: 100, maxTimeout: 100 };
const OWNER_ONLY_DIRECTORY = 0o700;
const OWNER_ONLY_FILE = 0o600;

/** Pi's key of an http server's login. A stdio server, which has none in Pi, goes by a hash of its connection. */
export async function loginKey(name: string, target: LoginTarget | ConnectorConnection): Promise<string> {
  const { mcpNamespace } = await import("@earendil-works/pi-mcp");
  return `${mcpNamespace(name)}|${loginAddress(target)}`;
}

/** The `serverUrl` of a stored login. */
export function loginAddress(target: LoginTarget | ConnectorConnection): string {
  if ("url" in target) return String(new URL(target.url));
  const environment = Object.entries(target.env ?? {}).sort(([left], [right]) => (left < right ? -1 : 1));
  return `stdio:${sha256(JSON.stringify([target.command, target.args, environment]))}`;
}

export class McpAuthFile {
  private readonly path: string;

  constructor(private readonly agentDir: string) {
    this.path = join(agentDir, "mcp-auth.json");
  }

  async load(key: string): Promise<McpOAuthState | undefined> {
    if (!existsSync(this.path)) return undefined;
    return this.withFileLock(() => this.readStates()[key]);
  }

  /** Call it while holding the login's renewal lock. */
  async save(key: string, state: McpOAuthState): Promise<void> {
    this.createWhenMissing();
    await this.withFileLock(() => this.writeStates({ ...this.readStates(), [key]: state }));
  }

  /** Call it while holding the login's renewal lock. */
  async remove(key: string): Promise<void> {
    if (!existsSync(this.path)) return;
    await this.withFileLock(() => {
      const { [key]: removed, ...others } = this.readStates();
      if (removed) this.writeStates(others);
    });
  }

  /** Runs `action` while no other process or caller renews this login. Not reentrant. */
  async withRenewalLock<Result>(key: string, action: () => Promise<Result>): Promise<Result> {
    mkdirSync(this.agentDir, { recursive: true, mode: OWNER_ONLY_DIRECTORY });
    const lockPath = join(this.agentDir, `mcp-auth-refresh-${sha256(key).slice(0, 16)}`);
    const release = await lock(lockPath, { realpath: false, stale: RENEWAL_LOCK_STALE_MS, retries: RENEWAL_LOCK_RETRIES });
    try {
      return await action();
    } finally {
      await release();
    }
  }

  /** One login as the store Pi's MCP package works on. */
  storeOf(key: string): McpOAuthServerStore {
    return {
      load: () => this.load(key),
      save: (state) => this.save(key, state),
      withRefreshLock: (action) => this.withRenewalLock(key, action),
    };
  }

  private createWhenMissing(): void {
    if (existsSync(this.path)) return;
    mkdirSync(this.agentDir, { recursive: true, mode: OWNER_ONLY_DIRECTORY });
    try {
      writeFileSync(this.path, "{}", { flag: "wx", mode: OWNER_ONLY_FILE });
    } catch (cause) {
      const isCreatedMeanwhile = (cause as NodeJS.ErrnoException).code === "EEXIST";
      if (!isCreatedMeanwhile) throw cause;
    }
  }

  /** `action` is synchronous to keep the lock short: Pi gives up on it after 200 ms. */
  private async withFileLock<Result>(action: () => Result): Promise<Result> {
    const release = await lock(this.path, { retries: FILE_LOCK_RETRIES });
    try {
      return action();
    } finally {
      await release();
    }
  }

  private readStates(): LoginStates {
    const content = readFileSync(this.path, "utf8");
    if (content.trim() === "") return {};
    const states = parsedJson(content);
    if (!isPlainObject(states)) throw new EngineError("unavailable", `Pi's login file ${this.path} is damaged: it holds no JSON object`);
    return states as LoginStates;
  }

  /** In place, as Pi does: the file may be a symlink. */
  private writeStates(states: LoginStates): void {
    writeFileSync(this.path, `${JSON.stringify(states, null, 2)}\n`, { mode: OWNER_ONLY_FILE });
  }
}

/** undefined: no JSON. */
function parsedJson(content: string): unknown {
  try {
    return JSON.parse(content);
  } catch {
    return undefined;
  }
}

/** Resolves to the release, which never rejects: a lock lost meanwhile needs none. */
async function lock(path: string, options: { realpath?: boolean; stale?: number; retries: typeof FILE_LOCK_RETRIES }): Promise<() => Promise<void>> {
  const { default: lockfile } = await import("proper-lockfile");
  try {
    const release = await lockfile.lock(path, { ...options, onCompromised: () => {} });
    return () => release().catch(() => undefined);
  } catch (cause) {
    const isHeldElsewhere = (cause as NodeJS.ErrnoException).code === "ELOCKED";
    if (!isHeldElsewhere) throw cause;
    throw new EngineError("unavailable", "Another program is using Pi's connector logins. Try again in a moment");
  }
}

function sha256(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}
