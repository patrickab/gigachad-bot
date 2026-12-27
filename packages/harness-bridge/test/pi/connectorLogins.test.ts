// The connector logins over a temporary agent dir and a local OAuth MCP server: what lands in `mcp-auth.json`, that a
// login is renewed once, what a failed sign-in or renewal leaves, and where a key arrives.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SignInRefused, type Connector, type ConnectorSignIn, type McpServer, type SignInInteraction, type SignInQuestion } from "harness-bridge";
import { piConnectorLogins } from "../../src/pi/connectorLogins";
import { startOAuthMcpServer, type OAuthMcpServer } from "../support/oauthMcpServer";

const FOREIGN_KEY = "mcp__other|https://other.example/mcp";
const FOREIGN_LOGIN = { serverUrl: "https://other.example/mcp", tokens: { access_token: "foreign", token_type: "Bearer" }, unknown: 1 };
const SECRET = "very-secret-value";

let agentDir: string;
let authPath: string;
let server: OAuthMcpServer;

beforeEach(async () => {
  agentDir = await mkdtemp(join(tmpdir(), "connector-logins-"));
  authPath = join(agentDir, "mcp-auth.json");
  await writeFile(authPath, JSON.stringify({ [FOREIGN_KEY]: FOREIGN_LOGIN }));
  server = startOAuthMcpServer();
});

afterEach(async () => {
  await server.stop();
  await rm(agentDir, { recursive: true, force: true });
});

function httpConnector(signIn: ConnectorSignIn, url = server.url): Connector {
  return { name: "my-notes", label: "Notes", description: "", connection: { type: "http", url }, signIn };
}

function serverOf(connector: Connector): McpServer {
  const { type: _type, ...connection } = connector.connection;
  return { name: connector.name, ...connection, signIn: connector.signIn } as McpServer;
}

type Owner = SignInInteraction & { questions: SignInQuestion[] };

/** An owner who opens the page in a browser on this machine and answers text questions with `answers`, in turn. */
function owner({ answers = [], opensPage = true, signal = new AbortController().signal }: { answers?: string[]; opensPage?: boolean; signal?: AbortSignal } = {}): Owner {
  const questions: SignInQuestion[] = [];
  return {
    signal,
    questions,
    ask(question, questionSignal) {
      questions.push(question);
      const answer = answers.shift();
      if (answer !== undefined) return Promise.resolve(answer);
      return new Promise((_, reject) => {
        const withdrawn = AbortSignal.any([signal, ...(questionSignal ? [questionSignal] : [])]);
        withdrawn.addEventListener("abort", () => reject(withdrawn.reason), { once: true });
      });
    },
    show(info) {
      if (opensPage && info.type === "page") void fetch(info.url).then((page) => page.text());
    },
  };
}

async function storedLogins() {
  return JSON.parse(await readFile(authPath, "utf8"));
}

const browserConnector = () => httpConnector({ type: "browser" });
const loginKeyInFile = () => `mcp__my_notes|${server.url}`;

const request = () => ({ method: "POST", headers: new Headers({ "x-caller": "caller" }), body: "{}" });

async function rejection(promise: Promise<unknown>): Promise<unknown> {
  return promise.then(
    () => undefined,
    (cause: unknown) => cause,
  );
}

describe("browser sign-in", () => {
  test("is stored under Pi's key, beside the entries of others", async () => {
    const logins = piConnectorLogins({ agentDir });
    expect(await logins.state(browserConnector())).toBe("signed_out");

    await logins.signIn(browserConnector(), owner());

    expect(await logins.state(browserConnector())).toBe("signed_in");
    expect(await storedLogins()).toEqual({
      [FOREIGN_KEY]: FOREIGN_LOGIN,
      [loginKeyInFile()]: expect.objectContaining({ serverUrl: server.url, tokens: expect.objectContaining({ access_token: "access-1" }) }),
    });
    const answer = await logins.fetch(serverOf(browserConnector()), request());
    expect(await answer.json()).toMatchObject({ authorization: "Bearer access-1", "x-caller": "caller" });
  });

  test("completes with the address pasted from another machine's browser", async () => {
    const logins = piConnectorLogins({ agentDir });
    let pageUrl = "";
    const remoteOwner: SignInInteraction = {
      signal: new AbortController().signal,
      show: (info) => void (info.type === "page" && (pageUrl = info.url)),
      ask: async () => (await fetch(pageUrl, { redirect: "manual" })).headers.get("location")!,
    };
    await logins.signIn(browserConnector(), remoteOwner);
    expect(await logins.state(browserConnector())).toBe("signed_in");
  });

  test("with an own client uses it for the sign-in and for every renewal", async () => {
    const connector = httpConnector({ type: "browser", ownClient: {} });
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(connector, owner({ answers: ["own-id", SECRET] }));
    expect(server.lastClient).toEqual({ id: "own-id", secret: SECRET });

    server.lastClient = undefined;
    server.revokeAccessTokens();
    expect((await logins.fetch(serverOf(connector), request())).status).toBe(200);
    expect(server.lastClient as unknown).toEqual({ id: "own-id", secret: SECRET });
  });

  test("keeps the old login when it is cancelled", async () => {
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(browserConnector(), owner());
    const before = await storedLogins();

    const controller = new AbortController();
    const hesitant = owner({ opensPage: false, signal: controller.signal });
    hesitant.show = () => controller.abort(new Error("cancelled by the owner"));
    const cause = await rejection(logins.signIn(browserConnector(), hesitant));

    expect(cause).toBe(controller.signal.reason);
    expect(await storedLogins()).toEqual(before);
  });

  test("keeps the old login when the service refuses, and quotes neither its reply nor the client secret", async () => {
    const connector = httpConnector({ type: "browser", ownClient: {} });
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(connector, owner({ answers: ["own-id", "first-secret"] }));
    const before = await storedLogins();

    for (const error of ["invalid_client", "invalid_grant", "server_error"]) {
      server.tokenReply = () => Response.json({ error, error_description: `raw reply ${SECRET}` }, { status: 400 });
      const cause = await rejection(logins.signIn(connector, owner({ answers: ["own-id", SECRET] })));
      expect(cause).toBeInstanceOf(SignInRefused);
      expect(Bun.inspect(cause)).not.toContain(SECRET);
    }
    expect(await storedLogins()).toEqual(before);
  });

  test("refuses an address of another sign-in without quoting it", async () => {
    const pasted = `http://127.0.0.1:1/callback?code=${SECRET}&state=other`;
    const cause = await rejection(
      piConnectorLogins({ agentDir }).signIn(browserConnector(), owner({ opensPage: false, answers: [pasted] })),
    );
    expect(cause).toBeInstanceOf(SignInRefused);
    expect(Bun.inspect(cause)).not.toContain(SECRET);
  });
});

describe("renewal", () => {
  test("two instances whose token is due at once renew it once and both go on", async () => {
    server.tokenLifetimeSeconds = 1;
    await piConnectorLogins({ agentDir }).signIn(browserConnector(), owner());
    server.tokenLifetimeSeconds = 3600;

    const instances = [piConnectorLogins({ agentDir }), piConnectorLogins({ agentDir })];
    const answers = await Promise.all(instances.map((logins) => logins.fetch(serverOf(browserConnector()), request())));

    expect(answers.map(({ status }) => status)).toEqual([200, 200]);
    expect(server.renewalCount).toBe(1);
  });

  const finalRefusals = [
    { reason: "invalid_grant", reply: () => Response.json({ error: "invalid_grant" }, { status: 400 }) },
    { reason: "invalid_grant with status 500", reply: () => Response.json({ error: "invalid_grant" }, { status: 500 }) },
    { reason: "bad_refresh_token", reply: () => Response.json({ error: "bad_refresh_token" }) }, // GitHub
    { reason: "invalid_refresh_token", reply: () => Response.json({ error: "invalid_refresh_token" }) }, // Slack
    { reason: "a 401 without an error code", reply: () => new Response("refresh token revoked", { status: 401 }) },
  ];
  for (const { reason, reply } of finalRefusals) {
    test(`refused with ${reason} ends as expired, and the request answers the server's 401`, async () => {
      const logins = piConnectorLogins({ agentDir });
      await logins.signIn(browserConnector(), owner());
      server.revokeAccessTokens();
      server.tokenReply = reply;

      const answer = await logins.fetch(serverOf(browserConnector()), request());

      expect(answer.status).toBe(401);
      expect(await answer.text()).toBe("raw refusal");
      expect(await logins.state(browserConnector())).toBe("expired");
    });
  }

  test("an access token without a refresh token ends as expired once the server refuses it", async () => {
    server.tokenReply = () => Response.json({ access_token: "unknown-to-the-server", token_type: "Bearer" });
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(browserConnector(), owner());
    expect(await logins.state(browserConnector())).toBe("signed_in");

    expect((await logins.fetch(serverOf(browserConnector()), request())).status).toBe(401);
    expect(await logins.state(browserConnector())).toBe("expired");
  });

  test("without published metadata goes past a 502 at discovery", async () => {
    server.isMetadataPublished = false;
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(browserConnector(), owner());
    server.revokeAccessTokens();

    expect((await logins.fetch(serverOf(browserConnector()), request())).status).toBe(200);
  });

  const passingFailures = [
    { reason: "a gateway error", reply: () => new Response("bad gateway", { status: 502 }) },
    { reason: "an unknown code with status 503", reply: () => Response.json({ error: "maintenance" }, { status: 503 }) },
    { reason: "a rate limit with status 200", reply: () => Response.json({ error: "ratelimited" }) },
  ];
  for (const { reason, reply } of passingFailures) {
    test(`failing for ${reason} keeps the login, which is renewed later`, async () => {
      const logins = piConnectorLogins({ agentDir });
      await logins.signIn(browserConnector(), owner());
      const before = await storedLogins();
      server.revokeAccessTokens();
      server.tokenReply = reply;

      expect((await logins.fetch(serverOf(browserConnector()), request())).status).toBe(401);
      expect(await storedLogins()).toEqual(before);

      server.tokenReply = undefined;
      expect((await logins.fetch(serverOf(browserConnector()), request())).status).toBe(200);
    });
  }
});

describe("key", () => {
  test("reaches an http server in the connector's header, and nothing once signed out", async () => {
    const connector = httpConnector({ type: "key", header: "x-api-key", prefix: "Key " }, server.openUrl);
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(connector, owner({ answers: [` ${SECRET}\n`] }));

    const answer = await logins.fetch(serverOf(connector), request());
    expect(await answer.json()).toMatchObject({ "x-api-key": `Key ${SECRET}` });

    await logins.signOut(connector);
    expect(await logins.state(connector)).toBe("signed_out");
    expect(await storedLogins()).toEqual({ [FOREIGN_KEY]: FOREIGN_LOGIN });
    expect(await (await logins.fetch(serverOf(connector), request())).json()).not.toHaveProperty("x-api-key");
  });

  test("fills a stdio server's variable, for this connection alone", async () => {
    const connector: Connector = {
      ...httpConnector({ type: "key", environmentVariable: "NOTES_KEY" }),
      connection: { type: "stdio", command: "notes", args: ["--mcp"] },
    };
    const logins = piConnectorLogins({ agentDir });
    await logins.signIn(connector, owner({ answers: [SECRET] }));

    expect(await logins.environment({ ...serverOf(connector), env: {} } as McpServer)).toEqual({ NOTES_KEY: SECRET });
    expect(await logins.environment({ ...serverOf(connector), args: ["--other"] } as McpServer)).toEqual({});
  });

  test("that no header can carry is refused without quoting it", async () => {
    const connector = httpConnector({ type: "key", header: "x-api-key", prefix: "" });
    const cause = await rejection(piConnectorLogins({ agentDir }).signIn(connector, owner({ answers: [`${SECRET}\nsecond line`] })));
    expect(cause).toBeInstanceOf(SignInRefused);
    expect(Bun.inspect(cause)).not.toContain(SECRET);
  });
});

test("a damaged login file is left as it is and not quoted", async () => {
  const damaged = `{"token": "${SECRET}`;
  await writeFile(authPath, damaged);
  const connector = httpConnector({ type: "key", header: "x-api-key", prefix: "" });
  const logins = piConnectorLogins({ agentDir });

  expect(Bun.inspect(await rejection(logins.state(connector)))).not.toContain(SECRET);
  expect(await rejection(logins.signIn(connector, owner({ answers: ["key"] })))).toBeInstanceOf(SignInRefused);
  expect(await readFile(authPath, "utf8")).toBe(damaged);
});

test("a login file that cannot be read is an EngineError", async () => {
  await rm(authPath, { force: true });
  await mkdir(authPath);
  const connector = httpConnector({ type: "key", header: "x-api-key", prefix: "" });

  const cause = await rejection(piConnectorLogins({ agentDir }).state(connector));
  expect(cause).toMatchObject({ code: "unavailable" });
});

test("a login file made here is readable by its owner only", async () => {
  await rm(authPath);
  await piConnectorLogins({ agentDir }).signIn(httpConnector({ type: "key", header: "x-api-key", prefix: "" }), owner({ answers: ["key"] }));
  expect((await stat(authPath)).mode & 0o777).toBe(0o600);
});
