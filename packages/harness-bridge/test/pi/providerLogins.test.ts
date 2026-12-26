// The login kind `provider` over a temporary agent dir, with the services' answers faked at `fetch`: what lands in
// `auth.json`, what stays there after a failure, what is listed, and that a refusal quotes nothing it must not.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SignInRefused, type Login, type LoginKind, type SignInInfo, type SignInInteraction, type SignInQuestion } from "harness-bridge";
import { providerLogins } from "harness-bridge/pi";

const realFetch = globalThis.fetch;
const STORED_KEY = { type: "api_key", key: "stored-before" };
const PASTED_CODE = "the-pasted-code";
const ENVIRONMENT_KEY = "MISTRAL_API_KEY";

let agentDir: string;
let logins: LoginKind;
let savedEnvironmentKey: string | undefined;
/** What the faked service answers; a request without one fails the sign-in. */
let serviceReply: () => Response;
let requests: string[];

beforeEach(async () => {
  agentDir = await mkdtemp(join(tmpdir(), "provider-logins-"));
  logins = providerLogins({ agentDir });
  requests = [];
  serviceReply = () => new Response("unexpected request", { status: 500 });
  globalThis.fetch = (async (url: string | URL) => {
    requests.push(String(url));
    return serviceReply();
  }) as unknown as typeof fetch;
  savedEnvironmentKey = process.env[ENVIRONMENT_KEY];
  delete process.env[ENVIRONMENT_KEY];
});

afterEach(async () => {
  globalThis.fetch = realFetch;
  if (savedEnvironmentKey === undefined) delete process.env[ENVIRONMENT_KEY];
  else process.env[ENVIRONMENT_KEY] = savedEnvironmentKey;
  await rm(agentDir, { recursive: true, force: true });
});

function store(credentials: object): Promise<void> {
  return writeFile(join(agentDir, "auth.json"), JSON.stringify(credentials));
}

async function stored(): Promise<Record<string, unknown>> {
  return JSON.parse(await readFile(join(agentDir, "auth.json"), "utf8"));
}

async function listed(name: string): Promise<Login | undefined> {
  return (await logins.list()).find(({ id }) => id === `provider:${name}`);
}

/** An owner who gives `answer` to every question, or none at all, and what was asked and shown. */
function owner(answer?: string): SignInInteraction & { asked: SignInQuestion[]; shown: SignInInfo[]; abort: AbortController } {
  const abort = new AbortController();
  const asked: SignInQuestion[] = [];
  const shown: SignInInfo[] = [];
  return {
    abort,
    asked,
    shown,
    signal: abort.signal,
    show: (info) => void shown.push(info),
    ask: (question, signal) => {
      asked.push(question);
      if (answer !== undefined) return Promise.resolve(answer);
      const closing = signal ? AbortSignal.any([abort.signal, signal]) : abort.signal;
      return new Promise((_, reject) => closing.addEventListener("abort", () => reject(closing.reason), { once: true }));
    },
  };
}

test("a key is stored beside the other logins and listed as signed in", async () => {
  await store({ groq: STORED_KEY });
  const typing = owner("the-key\n");

  await logins.signIn("mistral", "key", typing);

  expect(typing.asked).toMatchObject([{ type: "secret" }]);
  expect(await stored()).toEqual({ groq: STORED_KEY, mistral: { type: "api_key", key: "the-key" } });
  expect(await listed("mistral")).toMatchObject({ label: "Mistral", state: "signed_in", canSignOut: true, note: null });
});

test("a browser sign-in shows the page, takes the pasted code and stores the login", async () => {
  serviceReply = () => Response.json({ access_token: "access", refresh_token: "refresh", expires_in: 3600 });
  const pasting = owner(PASTED_CODE);

  await logins.signIn("anthropic", "browser", pasting);

  expect(pasting.asked).toMatchObject([{ type: "pasted_address" }]);
  expect(pasting.shown[0]).toMatchObject({ type: "page", url: expect.stringContaining("https://claude.ai/") });
  expect(await stored()).toMatchObject({ anthropic: { type: "oauth", access: "access", refresh: "refresh" } });
  expect(await listed("anthropic")).toMatchObject({ state: "signed_in", canSignOut: true });
});

test("a device sign-in shows the code without asking how to sign in", async () => {
  const reply = { device_auth_id: "device", user_code: "ABCD-1234", interval: 1 };
  serviceReply = () => Response.json(reply);
  const waiting = owner();
  waiting.show = (info) => {
    waiting.shown.push(info);
    waiting.abort.abort(new Error("the owner left"));
  };

  await expect(logins.signIn("openai-codex", "device_code", waiting)).rejects.toThrow("the owner left");

  expect(waiting.asked).toEqual([]);
  expect(waiting.shown).toMatchObject([{ type: "device_code", code: "ABCD-1234", expiresAt: expect.any(String) }]);
});

test("an aborted sign-in leaves the login stored before and stops listening for the browser", async () => {
  await store({ openrouter: STORED_KEY });
  const leaving = owner();
  const signingIn = logins.signIn("openrouter", "browser", leaving);
  while (leaving.asked.length === 0) await Bun.sleep(5);
  const page = leaving.shown.find((info) => info.type === "page");
  const callbackUrl = new URL(page?.url ?? "").searchParams.get("callback_url") ?? "";
  expect((await realFetch(callbackUrl)).status).toBe(400); // It listens: a call without a code is refused

  leaving.abort.abort(new Error("the owner left"));

  await expect(signingIn).rejects.toThrow("the owner left");
  await expect(realFetch(callbackUrl)).rejects.toThrow();
  expect(await stored()).toEqual({ openrouter: STORED_KEY });
});

test("a refused sign-in leaves the login stored before and quotes neither the code nor the reply", async () => {
  await store({ anthropic: STORED_KEY });
  serviceReply = () => Response.json({ error: "invalid_grant", error_description: `${PASTED_CODE} is used up` }, { status: 400 });

  const refusal = await logins.signIn("anthropic", "browser", owner(PASTED_CODE)).catch((error: unknown) => error);

  expect(refusal).toBeInstanceOf(SignInRefused);
  expect((refusal as Error).message).toBe("Anthropic did not accept the sign-in (400). Start it again");
  expect((refusal as Error).cause).toBeUndefined();
  expect(await stored()).toEqual({ anthropic: STORED_KEY });
});

test("an empty key does not replace the stored one", async () => {
  await store({ mistral: STORED_KEY });
  await expect(logins.signIn("mistral", "key", owner(" "))).rejects.toBeInstanceOf(SignInRefused);
  expect(await stored()).toEqual({ mistral: STORED_KEY });
});

test("a blank account id does not replace the stored login", async () => {
  await store({ "cloudflare-workers-ai": STORED_KEY });
  const typing = owner();
  typing.ask = async (question) => (question.type === "secret" ? "the-key" : " ");

  await expect(logins.signIn("cloudflare-workers-ai", "key", typing)).rejects.toBeInstanceOf(SignInRefused);

  expect(await stored()).toEqual({ "cloudflare-workers-ai": STORED_KEY });
});

test("Bedrock's credential chain is confirmed with a blank answer", async () => {
  const confirming = owner();
  confirming.ask = async (question) => (question.type === "select" ? "credential-chain" : "");

  await logins.signIn("amazon-bedrock", "key", confirming);

  expect(await stored()).toEqual({ "amazon-bedrock": { type: "api_key" } });
});

test("a key from the environment is signed in, with nothing to sign out", async () => {
  process.env[ENVIRONMENT_KEY] = "key-of-the-environment";
  const login = await listed("mistral");
  expect(login).toMatchObject({ state: "signed_in", canSignOut: false, note: expect.stringContaining(ENVIRONMENT_KEY) });
  expect(JSON.stringify(login)).not.toContain("key-of-the-environment");
});

test("a login is expired only when it has ended and cannot be renewed; listing asks no service", async () => {
  await store({
    anthropic: { type: "oauth", access: "access", refresh: "refresh", expires: 1 },
    xai: { type: "oauth", access: "access", refresh: "", expires: 1 },
  });
  expect((await listed("anthropic"))?.state).toBe("signed_in");
  expect(await listed("xai")).toMatchObject({ state: "expired", canSignOut: true });
  expect((await listed("groq"))?.methods).toEqual([{ method: "key", label: "Groq API key" }]);
  expect(requests).toEqual([]);
});

test("a provider that only models.json defines is not listed", async () => {
  const ollama = { baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "none", models: [{ id: "model" }] };
  await writeFile(join(agentDir, "models.json"), JSON.stringify({ providers: { ollama } }));
  expect(await listed("ollama")).toBeUndefined();
  expect(await listed("groq")).toBeDefined();
});

test("signing out removes only that provider", async () => {
  await store({ groq: STORED_KEY, mistral: STORED_KEY });

  await logins.signOut("mistral");
  await logins.signOut("deepseek");

  expect(await stored()).toEqual({ groq: STORED_KEY });
  expect(await listed("mistral")).toMatchObject({ state: "signed_out", canSignOut: false });
});
