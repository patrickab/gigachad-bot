// Signs in or registers with a passkey in a running Chrome: a virtual authenticator exists only while one button of the
// page is pressed, because whoever reaches the page's debugger could read a key left in it.
import { isRecord } from "../json.ts";

/** A credential as the backend stores it; all but the site is base64. */
export type Passkey = { credentialId: string; privateKey: string; rpId: string; userHandle: string };

type CdpParams = Record<string, unknown>;
type CdpEvent = { method: string; sessionId?: string; params: CdpParams };
type CdpConnection = {
  send(method: string, params?: CdpParams, sessionId?: string): Promise<CdpParams>;
  /** The params of the next `method` event of `sessionId`; rejects after `timeoutMs`. */
  waitFor(method: string, sessionId: string, timeoutMs: number): Promise<CdpParams>;
  close(): void;
};

export const CEREMONY_TIMEOUT_MS = 30_000;
/** How long a ceremony may still finish after its press failed. */
const FAILED_PRESS_GRACE_MS = 2_000;

const AUTHENTICATOR = {
  protocol: "ctap2",
  transport: "internal",
  hasResidentKey: true,
  hasUserVerification: true,
  isUserVerified: true,
  automaticPresenceSimulation: true,
};

/** Runs `press` on the page at `pageUrl` and answers once the page got a signature of `passkey`. */
export async function signInWithPasskey(cdpUrl: string, pageUrl: string, passkey: Passkey, press: () => Promise<void>, timeoutMs = CEREMONY_TIMEOUT_MS): Promise<void> {
  await withAuthenticator(cdpUrl, pageUrl, async (cdp, sessionId, authenticatorId) => {
    // Sites refuse a counter that falls: the time only grows, whichever host signs
    const signCount = Math.floor(Date.now() / 1000);
    await cdp.send("WebAuthn.addCredential", { authenticatorId, credential: { ...passkey, isResidentCredential: true, signCount } }, sessionId);
    const signed = cdp.waitFor("WebAuthn.credentialAsserted", sessionId, timeoutMs);
    await pressWhileWaiting(press, signed);
  });
}

/** Runs `press` on the page at `pageUrl` and answers with the passkey the page registered. */
export async function registerPasskey(cdpUrl: string, pageUrl: string, press: () => Promise<void>, timeoutMs = CEREMONY_TIMEOUT_MS): Promise<Passkey> {
  return withAuthenticator(cdpUrl, pageUrl, async (cdp, sessionId) => {
    const added = cdp.waitFor("WebAuthn.credentialAdded", sessionId, timeoutMs);
    const { credential } = await pressWhileWaiting(press, added);
    if (!isRecord(credential)) throw new Error("Chrome registered a passkey without telling it");
    const { credentialId, privateKey, rpId, userHandle } = credential;
    return { credentialId, privateKey, rpId, userHandle: userHandle ?? "" } as Passkey;
  });
}

/** Answers with the ceremony's event. It outweighs a failed press: the site may already know a passkey only we hold. */
async function pressWhileWaiting(press: () => Promise<void>, ceremony: Promise<CdpParams>): Promise<CdpParams> {
  const finished = ceremony.catch(() => undefined);
  try {
    await press();
  } catch (error) {
    const event = await Promise.race([finished, Bun.sleep(FAILED_PRESS_GRACE_MS)]);
    if (!event) throw error;
    return event;
  }
  return ceremony;
}

async function withAuthenticator<Result>(
  cdpUrl: string,
  pageUrl: string,
  use: (cdp: CdpConnection, sessionId: string, authenticatorId: string) => Promise<Result>,
): Promise<Result> {
  const cdp = await connect(cdpUrl);
  try {
    const { targetInfos } = (await cdp.send("Target.getTargets")) as { targetInfos: { targetId: string; type: string; url: string }[] };
    const pages = targetInfos.filter(({ type, url }) => type === "page" && url === pageUrl);
    if (pages.length !== 1) throw new Error(`${pages.length} tabs show this page: keep it open in exactly one`);
    const { sessionId } = (await cdp.send("Target.attachToTarget", { targetId: pages[0]!.targetId, flatten: true })) as { sessionId: string };
    await cdp.send("WebAuthn.enable", {}, sessionId);
    const { authenticatorId } = (await cdp.send("WebAuthn.addVirtualAuthenticator", { options: AUTHENTICATOR }, sessionId)) as { authenticatorId: string };
    return await use(cdp, sessionId, authenticatorId);
  } finally {
    cdp.close(); // Chrome drops the authenticator and its keys with the debugger session that added it
  }
}

async function connect(cdpUrl: string): Promise<CdpConnection> {
  const socket = new WebSocket(cdpUrl);
  const pending = new Map<number, { resolve(result: CdpParams): void; reject(error: Error): void }>();
  const listeners = new Set<(event: CdpEvent) => void>();
  let lastId = 0;
  await new Promise<void>((resolve, reject) => {
    socket.onopen = () => resolve();
    socket.onerror = () => reject(new Error("the browser's debugger does not answer"));
  });
  socket.onclose = () => {
    for (const { reject } of pending.values()) reject(new Error("the browser closed"));
    pending.clear();
  };
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(String(data)) as CdpEvent & { id?: number; result?: CdpParams; error?: { message: string } };
    if (message.id === undefined) {
      for (const listener of listeners) listener(message);
      return;
    }
    const call = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) call?.reject(new Error(message.error.message));
    else call?.resolve(message.result ?? {});
  };
  return {
    send: (method, params = {}, sessionId) =>
      new Promise((resolve, reject) => {
        const id = ++lastId;
        pending.set(id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params, sessionId }));
      }),
    waitFor: (method, sessionId, timeoutMs) =>
      new Promise((resolve, reject) => {
        const timeout = setTimeout(() => {
          listeners.delete(listener);
          reject(new Error("the page did not ask for a passkey after the click"));
        }, timeoutMs);
        const listener = (event: CdpEvent) => {
          if (event.method !== method || event.sessionId !== sessionId) return;
          clearTimeout(timeout);
          listeners.delete(listener);
          resolve(event.params);
        };
        listeners.add(listener);
      }),
    close: () => socket.close(),
  };
}
