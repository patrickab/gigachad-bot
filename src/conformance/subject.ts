// What a conformance suite is run against, and the per-suite engine connection every suite file shares.
// Suites use only the `Engine` contract, never anything of an adapter.
import { afterAll, beforeAll } from "bun:test";
import type { Engine, HarnessId, ModelId } from "harness-bridge";

/** Suites start the engine themselves; allow a slow adapter to connect. */
export const CONNECT_TIMEOUT_MS = 30_000;

/** The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn. */
export type ConformanceScenarios = {
  /** Streams assistant text in several steps over about a second, then completes. */
  slowReply(): string;
  /** Completes with a reasoning item before its assistant text. */
  reasoning(): string;
  /** Completes with one tool call and its result (`isError` when `fails`). */
  toolCall(opts?: { fails?: boolean }): string;
  /** Completes after writing `content` to `path` (relative to the session's workspace). */
  writeFile(path: string, content: string): string;
  /** Ends `failed` with reason `error`. */
  fail(): string;
  /** Keeps running until interrupted. */
  busy(): string;
};

export type ConformanceSubject = {
  /** Prefixes the suites' names. */
  name: string;
  connect(): Promise<Engine>;
  /** The harness and model the suites run sessions on. */
  harness: HarnessId;
  model: ModelId;
  /** A fresh, empty git repository (one initial commit) owned by the caller, one per call. */
  workspace(): Promise<string>;
  scenarios: ConformanceScenarios;
};

/**
 * Connects once before the enclosing `describe`'s tests and closes after them.
 * Call inside a `describe`; read the engine from the returned getter inside tests.
 */
export function useEngine(subject: ConformanceSubject): () => Engine {
  let engine: Engine | undefined;
  beforeAll(async () => {
    engine = await subject.connect();
  }, CONNECT_TIMEOUT_MS);
  afterAll(async () => {
    await engine?.close();
  });
  return () => {
    if (engine === undefined) throw new Error(`${subject.name}: the engine did not connect`);
    return engine;
  };
}
