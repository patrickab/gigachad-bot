// The login kind `claude`, with Anthropic's token endpoint faked at `fetch`: the login reaches the store and nothing
// else, and a refusal of the store is the sign-in's.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SignInRefused, type SignInInfo, type SignInInteraction } from "harness-bridge";
import { claudeAccountLogin } from "harness-bridge/pi";

const realFetch = globalThis.fetch;
const AGENT_DIR_VARIABLE = "PI_CODING_AGENT_DIR";
const STORED = JSON.stringify({ anthropic: { type: "api_key", key: "stored-before" } });

let agentDir: string;
let savedAgentDir: string | undefined;
let shown: SignInInfo[];

beforeEach(async () => {
  agentDir = await mkdtemp(join(tmpdir(), "claude-account-"));
  await writeFile(join(agentDir, "auth.json"), STORED);
  savedAgentDir = process.env[AGENT_DIR_VARIABLE];
  process.env[AGENT_DIR_VARIABLE] = agentDir;
  shown = [];
  globalThis.fetch = (async () =>
    Response.json({ access_token: "access", refresh_token: "refresh", expires_in: 3600 })) as unknown as typeof fetch;
});

afterEach(async () => {
  globalThis.fetch = realFetch;
  if (savedAgentDir === undefined) delete process.env[AGENT_DIR_VARIABLE];
  else process.env[AGENT_DIR_VARIABLE] = savedAgentDir;
  await rm(agentDir, { recursive: true, force: true });
});

/** An owner who pastes a code. */
const owner: SignInInteraction = {
  signal: new AbortController().signal,
  show: (info) => void shown.push(info),
  ask: async () => "the-pasted-code",
};

test("a sign-in hands the login to the store and leaves auth.json untouched", async () => {
  const stored: unknown[] = [];
  const kind = claudeAccountLogin(async (credential) => void stored.push(credential));

  await kind.signIn("account", "browser", owner);

  expect(stored).toMatchObject([{ type: "oauth", access: "access", refresh: "refresh" }]);
  expect(shown[0]).toMatchObject({ type: "page", message: expect.stringContaining("private window") });
  expect(await readFile(join(agentDir, "auth.json"), "utf8")).toBe(STORED);
  expect(await readdir(agentDir)).toEqual(["auth.json"]);
});

test("a refusal of the store is the sign-in's refusal", async () => {
  const refusal = new SignInRefused("Pi uses an Anthropic API key here");
  const kind = claudeAccountLogin(() => Promise.reject(refusal));

  await expect(kind.signIn("account", "browser", owner)).rejects.toBe(refusal);
});
