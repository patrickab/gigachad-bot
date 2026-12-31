// The `use_passkey` and `create_passkey` tools: the user approves, the thread's browser signs, the agent never gets a key.
import type { JsonSchema, SessionId } from "harness-bridge";
import type { Tool, ToolContext, ToolResult } from "harness-bridge/tools";
import { errorMessage } from "../json.ts";
import { type AgentBrowser, browserSessions, HumanHoldsControlError, parseJsonResponse } from "./browserSessions";
import { refusal, type ToolDeps, type ToolFactory } from "./deps";
import { registerPasskey, signInWithPasskey } from "./passkeyAuthenticator";

export type PasskeyBrowser = Pick<AgentBrowser, "run" | "control" | "keepOpen">;

type Page = { url: string; host: string; cdpUrl: string; press(): Promise<void> };

const INPUT_SCHEMA: JsonSchema = {
  type: "object",
  properties: {
    button: { type: "string", description: "The page's button that starts it: a ref (@eN) of the latest `browser` snapshot or a CSS selector. Do not click it yourself" },
    purpose: { type: "string", description: "Why it is needed, shown to the user" },
  },
  required: ["button", "purpose"],
};

export const passkeyTools: ToolFactory = (deps) => createPasskeyTools(deps, browserSessions);

export function createPasskeyTools({ secrets }: Pick<ToolDeps, "secrets">, browser: PasskeyBrowser): Tool[] {
  return [
    {
      name: "use_passkey",
      description:
        "Sign in with the passkey agents have for the site open in your `browser`. Asks the user unless they always allow it, " +
        "then presses `button` and signs. Go on with `browser` afterwards.",
      inputSchema: INPUT_SCHEMA,
      call: (input, context) =>
        onPage(browser, input, context, async (page, purpose) => {
          const answer = await secrets.usePasskey(context.session, page.host, purpose, context.signal);
          if ("declined" in answer) return refusal(`The user declined the passkey for ${page.host}.`);
          await signInWithPasskey(page.cdpUrl, page.url, answer.passkey, page.press);
          return { text: `Signed in to ${page.host} with the passkey. Take a snapshot to see the page.` };
        }),
    },
    {
      name: "create_passkey",
      description:
        "Register a passkey of its own for agents with the site open in your `browser`, only when the user asked for it. The user has " +
        "to be signed in there: ask them to sign in through the Browser panel and to hand control back. The user approves and chooses the vault, then `button` " +
        "is pressed and the passkey is stored.",
      inputSchema: INPUT_SCHEMA,
      call: (input, context) =>
        onPage(browser, input, context, async (page, purpose) => {
          const answer = await secrets.requestPasskey(context.session, page.host, purpose, context.signal);
          if ("declined" in answer) return refusal(`The user declined a new passkey for ${page.host}.`);
          const passkey = await registerPasskey(page.cdpUrl, page.url, page.press);
          try {
            await secrets.storePasskey(context.session, answer.handle, passkey);
          } catch (error) {
            return refusal(`${page.host} registered the passkey, but it could not be stored: ${errorMessage(error)}. Ask the user to remove it there.`);
          }
          return { text: `Agents now have a passkey for ${passkey.rpId}. The page may ask for a name to finish: take a snapshot.` };
        }),
    },
  ];
}

async function onPage(
  browser: PasskeyBrowser,
  { button, purpose }: Record<string, unknown>,
  { session, signal }: ToolContext,
  act: (page: Page, purpose: string) => Promise<ToolResult>,
): Promise<ToolResult> {
  if (typeof button !== "string" || typeof purpose !== "string" || !button || !purpose) return refusal("Pass a non-empty `button` and `purpose`.");
  if (button.startsWith("-")) return refusal("`button` is a ref or a CSS selector, not a flag.");
  // The user may take minutes to answer, and the page has to be the same afterwards
  const letGo = browser.keepOpen(session);
  try {
    if (browser.control(session).holder === "human") throw new HumanHoldsControlError();
    return await act(await openPage(browser, session, button, signal), purpose);
  } catch (error) {
    return refusal(errorMessage(error));
  } finally {
    letGo();
  }
}

async function openPage(browser: PasskeyBrowser, session: SessionId, button: string, signal: AbortSignal): Promise<Page> {
  const ask = async (args: string[], isAction: boolean) => parseJsonResponse(await browser.run(session, ["--json", ...args], { isAction, signal }), args);
  const { url } = (await ask(["get", "url"], false)) as { url: string };
  if (!url.startsWith("http")) throw new Error("Open the site's page in `browser` first.");
  const { cdpUrl } = (await ask(["get", "cdp-url"], false)) as { cdpUrl: string };
  return { url, host: new URL(url).hostname, cdpUrl, press: async () => void (await ask(["click", button], true)) };
}
