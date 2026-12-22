// Conformance suite: the stream of the browser a session's agent drives.
// - With `browser` declared: `browser(id)` fails `not_found` before a browser runs for the session; once the subject's
//   `openBrowser` made one run, it answers a `ws:` or `wss:` URL the stream endpoint accepts (it sends a message), and a
//   second call answers such a URL too (a URL is valid for connecting a short time only)
// - Without it: a definition listing the tool `browser` rejects `unsupported`, field `tools`
// Frames are not checked: an engine may need a real browser for them. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import { EngineError, type AgentDefinition, type SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TEST_TIMEOUT_MS = 60_000;
const BROWSER_AGENT: AgentDefinition = {
  systemPrompt: "",
  tools: ["browser"],
  mcpServers: [],
  skills: [],
  contextFiles: [],
};
const STREAM_PROTOCOLS = ["ws:", "wss:"];

export function registerBrowserSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: browser`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isBrowserDeclared = () => harnessCapabilities().has("browser");

    const createBrowserSession = async () =>
      engine().createSession({
        agent: BROWSER_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

    test("browser fails not_found until a browser runs, then answers an accepted stream URL on every call", async () => {
      if (!isBrowserDeclared()) return;
      const { id: session } = await createBrowserSession();
      const beforeBrowser = await engine().browser(session).catch((error: unknown) => error);
      expect(beforeBrowser).toBeInstanceOf(EngineError);
      expect(beforeBrowser).toMatchObject({ code: "not_found" });

      await openBrowserOf(subject)(session);

      for (const { streamUrl } of [await engine().browser(session), await engine().browser(session)]) {
        expect(STREAM_PROTOCOLS).toContain(new URL(streamUrl).protocol);
        expect(await isStreamAccepted(streamUrl)).toBe(true);
      }
    }, TEST_TIMEOUT_MS);

    test("without browser, a definition listing the tool browser rejects unsupported, field tools", async () => {
      if (isBrowserDeclared()) return;
      const error = await createBrowserSession().catch((rejection: unknown) => rejection);
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "unsupported", field: "tools", harness: subject.harness });
    });
  });
}

function openBrowserOf(subject: ConformanceSubject): (session: SessionId) => Promise<void> {
  const open = subject.openBrowser;
  if (open === undefined) throw new Error(`${subject.name}: the harness declares browser, so openBrowser is required`);
  return open;
}

/**
 * Whether a WebSocket to `streamUrl` opens and the engine sends a first message on it before closing; then closes it.
 * A refused socket never opens; one for an unknown browser closes without a message.
 */
function isStreamAccepted(streamUrl: string): Promise<boolean> {
  const socket = new WebSocket(streamUrl);
  return new Promise((resolve) => {
    socket.addEventListener("message", () => {
      socket.close();
      resolve(true);
    });
    socket.addEventListener("close", () => resolve(false));
  });
}
