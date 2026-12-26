/**
 * `logins.ts` over HTTP with a fake login kind: a flow from its question to its end, how it is cancelled and replaced,
 * the statuses of contract sign-in, and that no answer of a route holds what the owner entered.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { loginId, SignInRefused, type Login, type LoginKind, type SignInInteraction } from "harness-bridge";
import { createLogins, type SignInFlow } from "../src/logins.ts";
import { startServer } from "../src/server.ts";

const TOKENS = { full: "full-token", gateway: "gateway-token" };
const SECRET = "sk-the-secret";
const NOTION = loginId("fake", "notion");
const FROM_ENVIRONMENT = loginId("fake", "from-environment");

type Answer<Body> = { status: number; body: Body };

/** How the fake kind signs in; a test sets it. */
let signIn: (interaction: SignInInteraction) => Promise<void>;
let signedOut: string[];
/** The flows' signals, in the order the kind was started. */
let signals: AbortSignal[];
let server: ReturnType<typeof startServer>;

function fakeLogin(id: Login["id"], canSignOut: boolean): Login {
  return { id, label: id, state: "signed_in", methods: [{ method: "key", label: "Key" }], canSignOut, note: null };
}

const fakeKind: LoginKind = {
  kind: "fake",
  list: async () => [fakeLogin(NOTION, true), fakeLogin(FROM_ENVIRONMENT, false)],
  signIn: async (_name, _method, interaction) => {
    signals.push(interaction.signal);
    await signIn(interaction);
  },
  signOut: async (name) => void signedOut.push(name),
};

beforeEach(() => {
  signedOut = [];
  signals = [];
  signIn = async (interaction) => void (await interaction.ask({ type: "secret", message: "Key?" }));
  const logins = createLogins([fakeKind]);
  server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" }, logins });
});

afterEach(() => server.stop(true));

async function call<Body = { error: string }>(method: string, path: string, body?: object): Promise<Answer<Body>> {
  const response = await fetch(`http://127.0.0.1:${server.port}/logins${path}`, {
    method,
    headers: { authorization: `Bearer ${TOKENS.full}` },
    body: body && JSON.stringify(body),
  });
  const text = await response.text();
  expect(text).not.toContain(SECRET);
  return { status: response.status, body: (text ? JSON.parse(text) : null) as Body };
}

async function start(): Promise<string> {
  const { status, body } = await call<SignInFlow>("POST", "/sign-in", { login: NOTION, method: "key" });
  expect(status).toBe(200);
  return body.id;
}

/** The flow once `isReached` holds for it, asked for as a client does. */
async function flowOnce(id: string, isReached: (flow: SignInFlow) => boolean): Promise<SignInFlow> {
  for (;;) {
    const { body } = await call<SignInFlow>("GET", `/sign-in/${id}`);
    if (isReached(body)) return body;
    await Bun.sleep(5);
  }
}

const hasQuestion = (flow: SignInFlow) => flow.question !== null;
const hasEnded = (flow: SignInFlow) => flow.state !== "running";

test("a flow asks, takes the answer and is done", async () => {
  let received = "";
  signIn = async (interaction) => {
    interaction.show({ type: "page", url: "https://notion.example/approve" });
    received = await interaction.ask({ type: "secret", message: "Key?" });
  };
  const id = await start();
  const asking = await flowOnce(id, hasQuestion);
  expect(asking).toMatchObject({
    login: NOTION,
    state: "running",
    question: { type: "secret", message: "Key?" },
    page: { url: "https://notion.example/approve" },
  });

  const answered = await call("POST", `/sign-in/${id}/answer`, { question: asking.question?.id, value: SECRET });

  expect(answered).toMatchObject({ status: 200, body: { question: null } });
  expect(await flowOnce(id, hasEnded)).toEqual({
    id, login: NOTION, state: "done", question: null, page: null, deviceCode: null, progress: null, error: null,
  });
  expect(received).toBe(SECRET);
});

test("an answer to a question no longer open is 409", async () => {
  signIn = async (interaction) => {
    await interaction.ask({ type: "secret", message: "First" });
    await interaction.ask({ type: "text", message: "Second" });
  };
  const id = await start();
  const { question } = await flowOnce(id, hasQuestion);
  const answer = { question: question?.id, value: SECRET };

  expect((await call("POST", `/sign-in/${id}/answer`, answer)).status).toBe(200);
  expect((await call("POST", `/sign-in/${id}/answer`, answer)).status).toBe(409);
  expect((await flowOnce(id, hasQuestion)).question).toMatchObject({ message: "Second" });
});

test("a question withdrawn by its signal disappears while the flow goes on", async () => {
  const callbackArrived = new AbortController();
  const finish = Promise.withResolvers<void>();
  signIn = async (interaction) => {
    await interaction.ask({ type: "pasted_address", message: "Address?" }, callbackArrived.signal).catch(() => undefined);
    await finish.promise;
  };
  const id = await start();
  await flowOnce(id, hasQuestion);

  callbackArrived.abort();

  expect((await call<SignInFlow>("GET", `/sign-in/${id}`)).body).toMatchObject({ state: "running", question: null });
  finish.resolve();
  expect((await flowOnce(id, hasEnded)).state).toBe("done");
});

test("a second flow for the same login cancels the first and starts once that has ended", async () => {
  const events: string[] = [];
  signIn = async (interaction) => {
    const name = `flow ${signals.length}`;
    events.push(`${name} starts`);
    try {
      await interaction.ask({ type: "secret", message: "Key?" });
    } finally {
      await Bun.sleep(20); // As a kind that closes what it listened on
      events.push(`${name} ends`);
    }
  };
  const first = await start();
  await flowOnce(first, hasQuestion);

  const second = await start();
  await flowOnce(second, hasQuestion);

  expect((await call<SignInFlow>("GET", `/sign-in/${first}`)).body.state).toBe("cancelled");
  expect(events).toEqual(["flow 1 starts", "flow 1 ends", "flow 2 starts"]);
});

test("delete aborts the kind, and once more after the end changes nothing", async () => {
  const id = await start();
  await flowOnce(id, hasQuestion);

  expect((await call("DELETE", `/sign-in/${id}`)).status).toBe(204);
  expect(signals[0]?.aborted).toBe(true);
  expect((await call<SignInFlow>("GET", `/sign-in/${id}`)).body).toMatchObject({ state: "cancelled", question: null, error: null });
  expect((await call("DELETE", `/sign-in/${id}`)).status).toBe(204);
});

test.each([
  ["a refusal is shown as it is", () => new SignInRefused("The key is not valid"), "The key is not valid"],
  ["any other failure is not quoted", () => new Error(`${SECRET} is wrong`), "The sign-in failed. Start it again"],
])("%s", async (_title, failure, error) => {
  signIn = async () => Promise.reject(failure());
  expect(await flowOnce(await start(), hasEnded)).toMatchObject({ state: "failed", error });
});

test.each([
  ["an unknown login", "POST", "/sign-in", { login: "fake:unknown", method: "key" }, 404],
  ["a login of an unknown kind", "POST", "/sign-in", { login: "other:notion", method: "key" }, 404],
  ["a method the login does not offer", "POST", "/sign-in", { login: NOTION, method: "browser" }, 400],
  ["a body without the method", "POST", "/sign-in", { login: NOTION }, 400],
  ["an unknown flow", "GET", "/sign-in/unknown", undefined, 404],
  ["an answer to an unknown flow", "POST", "/sign-in/unknown/answer", { question: "1", value: SECRET }, 404],
  ["deleting an unknown flow", "DELETE", "/sign-in/unknown", undefined, 404],
  ["signing out of an unknown login", "POST", "/sign-out", { login: "fake:unknown" }, 404],
  ["signing out of a login kept elsewhere", "POST", "/sign-out", { login: FROM_ENVIRONMENT }, 409],
] as const)("%s is refused", async (_case, method, path, body, status) => {
  const answer = await call(method, path, body);
  expect(answer).toEqual({ status, body: { error: expect.any(String) } });
  expect(signedOut).toEqual([]);
});

test("logins are listed by kind and signed out by name", async () => {
  expect((await call<Login[]>("GET", "")).body.map(({ id }) => id)).toEqual([NOTION, FROM_ENVIRONMENT]);
  expect((await call<Login[]>("GET", "?kind=other")).body).toEqual([]);

  expect((await call("POST", "/sign-out", { login: NOTION })).status).toBe(204);
  expect(signedOut).toEqual(["notion"]);
});
