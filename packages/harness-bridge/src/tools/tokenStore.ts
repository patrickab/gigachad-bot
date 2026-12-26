// The tool server's tokens (contract `tool-server`, "Tokens"): issued tokens (one per thread, bound to its session)
// and fixed tokens (from the consumer's configuration, bound to no session), each resolving to a role and its tools.
// - Bound issued tokens persist in the optional `statePath` JSON file (mode 0600), rewritten after every bind and
//   revoke; writes are serialized so the file always holds the latest state
// - Issued tokens are kept in the order they were last bound, in memory and in the file: a session's last one is its
//   latest grant, also after a restart
// - An unbound issued token resolves to nothing: the HTTP layer (./toolServer.ts) answers 401 for it
import { randomBytes } from "node:crypto";
import { readFile, rename, writeFile } from "node:fs/promises";
import { EngineError, type SessionId } from "../contract";
import type { FixedToken } from "./types";

const TOKEN_BYTES = 32;
const STATE_FILE_MODE = 0o600;

export type Grant = { role: string; tools: readonly string[] };
export type ResolvedToken = (Grant & { kind: "issued"; session: SessionId }) | (Grant & { kind: "fixed" });

type IssuedToken = Grant & { session?: SessionId };
export type StoredToken = Grant & { token: string; session: SessionId };

export class TokenStore {
  private readonly fixed: ReadonlyMap<string, Grant>;
  private pendingWrite: Promise<void> = Promise.resolve();

  private constructor(
    fixedTokens: readonly FixedToken[],
    private readonly issued: Map<string, IssuedToken>,
    private readonly statePath: string | undefined,
  ) {
    this.fixed = new Map(fixedTokens.map(({ token, role, tools }) => [token, { role, tools }]));
  }

  /** Reads the bound tokens of `statePath`; a missing file is an empty state, an unreadable or malformed one rejects. */
  static async open(fixedTokens: readonly FixedToken[], statePath: string | undefined): Promise<TokenStore> {
    const stored = statePath === undefined ? [] : await readState(statePath);
    const issued = new Map<string, IssuedToken>(
      stored.map(({ token, session, role, tools }) => [token, { session, role, tools }]),
    );
    return new TokenStore(fixedTokens, issued, statePath);
  }

  issue(grant: Grant): string {
    const token = randomBytes(TOKEN_BYTES).toString("hex");
    this.issued.set(token, { role: grant.role, tools: [...grant.tools] });
    return token;
  }

  async bind(token: string, session: SessionId): Promise<void> {
    const issued = this.issued.get(token);
    if (issued === undefined) throw new EngineError("invalid_input", "Cannot bind a revoked tool server token");
    this.issued.delete(token);
    this.issued.set(token, { ...issued, session });
    await this.persist();
  }

  async revokeToken(token: string): Promise<void> {
    const wasBound = this.issued.get(token)?.session !== undefined;
    this.issued.delete(token);
    if (wasBound) await this.persist();
  }

  /** The tokens dropped. */
  async revokeSession(session: SessionId): Promise<string[]> {
    const tokensOfSession = [...this.issued].filter(([, issued]) => issued.session === session).map(([token]) => token);
    if (tokensOfSession.length === 0) return [];
    for (const token of tokensOfSession) this.issued.delete(token);
    await this.persist();
    return tokensOfSession;
  }

  resolve(token: string): ResolvedToken | undefined {
    const fixed = this.fixed.get(token);
    if (fixed !== undefined) return { kind: "fixed", ...fixed };
    const issued = this.issued.get(token);
    if (issued?.session === undefined) return undefined;
    return { kind: "issued", session: issued.session, role: issued.role, tools: issued.tools };
  }

  hasBoundToken(session: SessionId): boolean {
    return this.latestBound(session) !== undefined;
  }

  /** The token last bound to `session`. */
  latestBound(session: SessionId): StoredToken | undefined {
    return this.boundTokens().findLast((bound) => bound.session === session);
  }

  /** Waits for the last state file write. */
  async flush(): Promise<void> {
    await this.pendingWrite;
  }

  private persist(): Promise<void> {
    const { statePath } = this;
    if (statePath === undefined) return Promise.resolve();
    const write = this.pendingWrite.then(() => writeState(statePath, this.boundTokens()));
    this.pendingWrite = write.catch(() => {});
    return write;
  }

  private boundTokens(): StoredToken[] {
    return [...this.issued].flatMap(([token, { session, role, tools }]) =>
      session === undefined ? [] : [{ token, session, role, tools }],
    );
  }
}

async function readState(statePath: string): Promise<StoredToken[]> {
  let content: string;
  try {
    content = await readFile(statePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw new EngineError("invalid_input", `Cannot read tool server state ${statePath}: ${(error as Error).message}`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(content);
  } catch {
    throw new EngineError("invalid_input", `Tool server state ${statePath} is not JSON`);
  }
  if (!Array.isArray(parsed) || !parsed.every(isStoredToken)) {
    throw new EngineError("invalid_input", `Tool server state ${statePath} is not a list of bound tokens`);
  }
  return parsed;
}

async function writeState(statePath: string, tokens: StoredToken[]): Promise<void> {
  // A fresh temporary file gets the mode on creation; the rename replaces the state in one step.
  const temporaryPath = `${statePath}.${randomBytes(4).toString("hex")}.tmp`;
  await writeFile(temporaryPath, JSON.stringify(tokens, null, 2), { mode: STATE_FILE_MODE });
  await rename(temporaryPath, statePath);
}

function isStoredToken(value: unknown): value is StoredToken {
  if (typeof value !== "object" || value === null) return false;
  const { token, session, role, tools } = value as Record<string, unknown>;
  const isToolList = Array.isArray(tools) && tools.every((tool) => typeof tool === "string");
  return typeof token === "string" && typeof session === "string" && typeof role === "string" && isToolList;
}
