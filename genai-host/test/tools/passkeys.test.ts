// The passkey tools: which site is asked for, that nothing is pressed without the user's approval, and that a key is
// stored once and never stays in the browser. Chrome's debugger is faked.
import { afterEach, expect, test } from "bun:test";
import type { ToolContext } from "harness-bridge/tools";
import type { Passkey } from "../../src/tools/passkeyAuthenticator.ts";
import { createPasskeyTools, type PasskeyBrowser } from "../../src/tools/passkeys.ts";
import { fakeToolDeps, TEST_SESSION, type ToolDepsOverrides } from "../support/toolServer.ts";

const PAGE_URL = "https://login.tum.de/idp?host=example.org";
const INPUT = { button: "@e3", purpose: "sign in" };
const CONTEXT = { session: TEST_SESSION, role: "worker", signal: new AbortController().signal } as ToolContext;
const PASSKEY: Passkey = { credentialId: "aWQ=", privateKey: "a2V5", rpId: "tum.de", userHandle: "dXNlcg==" };

type FakeChrome = ReturnType<typeof startChrome>;
let chrome: FakeChrome | undefined;

afterEach(async () => {
  await chrome?.stop();
  chrome = undefined;
});

/** A debugger with `tabCount` tabs on the page; `emit` sends an event of the attached tab. */
function startChrome(tabCount = 1) {
  const closed = Promise.withResolvers<void>();
  const credentials: unknown[] = [];
  let emit = (_method: string, _params: object): void => {
    throw new Error("nobody attached");
  };
  const targetInfos = Array.from({ length: tabCount }, (_, index) => ({ targetId: `t${index}`, type: "page", url: PAGE_URL }));
  const results: Record<string, object> = {
    "Target.getTargets": { targetInfos },
    "Target.attachToTarget": { sessionId: "tab" },
    "WebAuthn.addVirtualAuthenticator": { authenticatorId: "authenticator" },
  };
  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch: (request, self) => (self.upgrade(request) ? undefined : new Response(null, { status: 400 })),
    websocket: {
      open(socket) {
        emit = (method, params) => void socket.send(JSON.stringify({ method, sessionId: "tab", params }));
      },
      message(socket, data) {
        const { id, method, params } = JSON.parse(String(data));
        if (method === "WebAuthn.addCredential") credentials.push(params.credential);
        socket.send(JSON.stringify({ id, result: results[method] ?? {} }));
      },
      close: () => closed.resolve(),
    },
  });
  return {
    url: `ws://127.0.0.1:${server.port}/`,
    credentials,
    closed: closed.promise,
    emit: (method: string, params: object) => emit(method, params),
    stop: () => server.stop(true),
  };
}

function browserOn(options: { cdpUrl?: string; holder?: "agent" | "human"; onClick?: () => void } = {}) {
  let clickCount = 0;
  let keptOpenCount = 0;
  const browser: PasskeyBrowser = {
    async run(_session, args) {
      if (args.includes("click")) {
        clickCount += 1;
        options.onClick?.();
      }
      const data = args.includes("url") ? { url: PAGE_URL } : { cdpUrl: options.cdpUrl ?? "ws://127.0.0.1:1/none" };
      return { stdout: JSON.stringify({ success: true, data }), stderr: "", exitCode: 0 };
    },
    control: () => ({ holder: options.holder ?? "agent", isAgentActing: false, lastAgentActionAt: null }),
    keepOpen: () => {
      keptOpenCount += 1;
      return () => void (keptOpenCount -= 1);
    },
  };
  return { browser, clickCount: () => clickCount, keptOpenCount: () => keptOpenCount };
}

type Secrets = NonNullable<ToolDepsOverrides["secrets"]>;

function call(name: "use_passkey" | "create_passkey", browser: PasskeyBrowser, secrets: Secrets = {}, input = INPUT) {
  const tool = createPasskeyTools(fakeToolDeps({ secrets }), browser).find((candidate) => candidate.name === name)!;
  return tool.call(input, CONTEXT);
}

const approveCreation: Secrets["requestPasskey"] = async () => ({ handle: "request-1" });
const approveUse: Secrets["usePasskey"] = async () => ({ passkey: PASSKEY });

test("a declined passkey presses nothing, the host asked for is the page's, and the browser stays open meanwhile", async () => {
  const askedHosts: string[] = [];
  const { browser, clickCount, keptOpenCount } = browserOn();
  const decline = async (_session: string, host: string) => {
    askedHosts.push(host);
    expect(keptOpenCount()).toBe(1);
    return { declined: true } as const;
  };
  for (const name of ["use_passkey", "create_passkey"] as const) {
    expect((await call(name, browser, { usePasskey: decline, requestPasskey: decline })).isError).toBe(true);
  }
  expect(askedHosts).toEqual(["login.tum.de", "login.tum.de"]);
  expect(clickCount()).toBe(0);
  expect(keptOpenCount()).toBe(0);
});

test("a button that is a flag reaches no command", async () => {
  const { browser, clickCount } = browserOn();
  expect((await call("use_passkey", browser, {}, { ...INPUT, button: "--cdp=9222" })).isError).toBe(true);
  expect(clickCount()).toBe(0);
});

test("while the user holds control nobody is asked for approval", async () => {
  let askedCount = 0;
  const ask = async () => {
    askedCount += 1;
    return { declined: true } as const;
  };
  const { browser } = browserOn({ holder: "human" });
  for (const name of ["use_passkey", "create_passkey"] as const) {
    expect((await call(name, browser, { usePasskey: ask, requestPasskey: ask })).isError).toBe(true);
  }
  expect(askedCount).toBe(0);
});

test("an approved sign-in signs with the user's passkey and leaves no key in the browser", async () => {
  chrome = startChrome();
  const { browser } = browserOn({ cdpUrl: chrome.url, onClick: () => chrome!.emit("WebAuthn.credentialAsserted", {}) });
  const result = await call("use_passkey", browser, { usePasskey: approveUse });
  expect(result.isError).toBeFalsy();
  expect(JSON.stringify(result)).not.toContain(PASSKEY.privateKey);
  expect(chrome.credentials).toEqual([expect.objectContaining(PASSKEY)]);
  await chrome.closed;
});

for (const isPressFailing of [false, true]) {
  test(`a passkey the site registered is stored${isPressFailing ? ", also when the click reports an error" : ""}`, async () => {
    chrome = startChrome();
    const stored: unknown[] = [];
    const onClick = () => {
      chrome!.emit("WebAuthn.credentialAdded", { credential: { ...PASSKEY, signCount: 1 } });
      if (isPressFailing) throw new Error("click timed out");
    };
    const { browser } = browserOn({ cdpUrl: chrome.url, onClick });
    const storePasskey: Secrets["storePasskey"] = async (_session, handle, passkey) => void stored.push([handle, passkey]);
    const result = await call("create_passkey", browser, { requestPasskey: approveCreation, storePasskey });
    expect(result.isError).toBeFalsy();
    expect(stored).toEqual([["request-1", PASSKEY]]);
    await chrome.closed;
  });
}

test("a passkey that cannot be stored is reported as registered at the site", async () => {
  chrome = startChrome();
  const { browser } = browserOn({ cdpUrl: chrome.url, onClick: () => chrome!.emit("WebAuthn.credentialAdded", { credential: PASSKEY }) });
  const storePasskey = async () => {
    throw new Error("vault is locked");
  };
  const result = await call("create_passkey", browser, { requestPasskey: approveCreation, storePasskey });
  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain("vault is locked");
  expect(JSON.stringify(result)).toContain("login.tum.de registered the passkey");
});

test("a failed click without a ceremony leaves no key in the browser", async () => {
  chrome = startChrome();
  const onClick = () => {
    throw new Error("no such button");
  };
  const { browser } = browserOn({ cdpUrl: chrome.url, onClick });
  const result = await call("use_passkey", browser, { usePasskey: approveUse });
  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain("no such button");
  await chrome.closed;
});

test("two tabs on the same page are refused before anything is pressed", async () => {
  chrome = startChrome(2);
  const { browser, clickCount } = browserOn({ cdpUrl: chrome.url });
  expect((await call("use_passkey", browser, { usePasskey: approveUse })).isError).toBe(true);
  expect(clickCount()).toBe(0);
  expect(chrome.credentials).toEqual([]);
});
