// Signs the owner in to a connector and answers the login, which `connectorLogins.ts` stores: with a key, or in the
// browser through Pi's MCP sign-in (contracts `sign-in`, `wave-agent-library-specification-237`).
// - The browser sign-in runs on an empty state in memory: on the stored one Pi drops the old client and its tokens
//   before the new login exists.
// - The browser may run on another machine, so the callback on this one and the pasted address are awaited at once.
// - Trap: errors of Pi's sign-in can quote the pasted address or the service's reply. They only choose one of the
//   sentences of `refusal`, and are neither passed on, set as a `cause` nor logged.
// Pi's MCP package loads with the first sign-in.
import type { McpClientMetadataDocuments, McpOAuthSettings, McpOAuthState, OAuthChallenge } from "@earendil-works/pi-mcp/oauth";
import { SignInRefused, type Connector, type ConnectorSignIn, type SignInInteraction, type SignInQuestion } from "harness-bridge";

import { loginAddress } from "./mcpAuthFile";

type BrowserSignIn = Extract<ConnectorSignIn, { type: "browser" }>;

const REQUEST_TIMEOUT_MS = 15_000;
const UNAUTHORIZED = 401;
/** What an http header can carry; a refused header value would be quoted in the error. */
const HEADER_TEXT = /^[\x20-\x7e]+$/;

/** How Pi names itself to a service: its published client documents list `/callback` on this machine, on any port. */
const CLIENT_DOCUMENTS: McpClientMetadataDocuments = {
  baseUrl: "https://pi.dev/oauth",
  listsRedirectUrl: (redirectUrl) => new URL(redirectUrl).pathname === "/callback",
};
export const PI_CLIENT = { clientName: "pi", clientMetadataDocuments: CLIENT_DOCUMENTS };

/** A request without an answer. A `TypeError`, because Pi's discovery goes on after any other error. */
export class Unreachable extends TypeError {}

/** What the owner reads for a failure of Pi's sign-in, by what its error text says. */
const REFUSALS: [cause: RegExp, sentence: (label: string) => string][] = [
  [
    /different sign-in|another redirect URI|does not match this sign-in/i,
    () => "This address belongs to another sign-in. Start again and use the page shown then",
  ],
  [
    /full redirect URL|authorization code$|sign-in cancelled/i,
    () => "No sign-in code was found in the answer. Start again and paste the whole address the browser ended on",
  ],
  [/callback timed out/i, () => "The sign-in was not completed in time. Start it again"],
  [
    /dynamic client registration/i,
    (label) => `${label} does not let gigachad register itself, so this connector needs a client id and secret of your own`,
  ],
];

export async function signInWithKey(connector: Connector, interaction: SignInInteraction): Promise<McpOAuthState> {
  const key = await askFilled(interaction, { type: "secret", message: `Key for ${connector.label}` }, "No key was entered");
  const isSentAsHeader = connector.connection.type === "http";
  if (isSentAsHeader && !HEADER_TEXT.test(key)) {
    throw new SignInRefused("The key contains characters a key cannot have. Copy it again");
  }
  return { serverUrl: loginAddress(connector.connection), tokens: { access_token: key, token_type: "Bearer" } };
}

/** Rejects with `SignInRefused`, or with the signal's abort; nothing keeps listening then. */
export async function signInWithBrowser(
  connector: Connector,
  serverUrl: string,
  signIn: BrowserSignIn,
  interaction: SignInInteraction,
): Promise<McpOAuthState> {
  try {
    return await signInThroughPi(connector.label, serverUrl, signIn, interaction);
  } catch (cause) {
    interaction.signal.throwIfAborted();
    throw cause instanceof SignInRefused ? cause : new SignInRefused(refusal(cause, connector.label, signIn));
  }
}

async function signInThroughPi(
  label: string,
  serverUrl: string,
  { scopes, ownClient }: BrowserSignIn,
  interaction: SignInInteraction,
): Promise<McpOAuthState> {
  const { completeMcpSignIn, listenForLoopbackSignIn, MemoryOAuthStateStore, startMcpSignIn, waitForLoopbackSignIn } = await import(
    "@earendil-works/pi-mcp/oauth"
  );
  const { signal } = interaction;
  const memory = new MemoryOAuthStateStore();
  const store = {
    load: () => memory.load(),
    save: (state: McpOAuthState) => memory.save(state),
    withRefreshLock: <Result>(action: () => Promise<Result>) => action(),
  };
  const listenSettings: McpOAuthSettings = { scope: scopes?.join(" "), callbackPort: ownClient?.callbackPort };

  const challenge = await signInChallenge(serverUrl, signal);
  const { callback, redirectUrl } = await listenForLoopbackSignIn({ serverUrl, store, settings: listenSettings, ...PI_CLIENT });
  try {
    const client = ownClient && (await askForClient(label, redirectUrl, interaction));
    const settings = { ...listenSettings, clientId: client?.client_id, clientSecret: client?.client_secret };
    const options = { serverUrl, store, settings, redirectUrl, challenge, signal, fetch: fetchOrUnreachable, ...PI_CLIENT };

    const authorization = await startMcpSignIn(options);
    if (authorization.kind === "authorized") throw new Error("A sign-in without a stored login cannot be renewed");
    interaction.show({
      type: "page",
      url: authorization.authorizationUrl,
      message: `Approve the access on the page of ${label}`,
    });
    const response = await waitForLoopbackSignIn({
      callback,
      authorization,
      signal,
      promptForRedirectUrl: (questionSignal) =>
        interaction.ask(
          {
            type: "pasted_address",
            message: "If the page cannot be reached after you approved, paste the address the browser ended on",
            placeholder: `${redirectUrl}?code=…`,
          },
          questionSignal,
        ),
    });
    await completeMcpSignIn({ ...options, authorization, response });

    const { clientInformation, tokens, tokensExpireAt, discovery } = memory.load()!;
    return { serverUrl: loginAddress({ url: serverUrl }), clientInformation: client ?? clientInformation, tokens, tokensExpireAt, discovery };
  } finally {
    await callback.close();
  }
}

/** What the server says about its sign-in when asked without one; some name the place of their metadata only here. */
async function signInChallenge(serverUrl: string, signal: AbortSignal): Promise<OAuthChallenge | undefined> {
  const { parseWwwAuthenticate } = await import("@earendil-works/pi-mcp/oauth");
  const response = await fetchOrUnreachable(serverUrl, {
    method: "POST",
    headers: { accept: "application/json, text/event-stream", "content-type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "gigachad", version: "1" } },
    }),
    signal: AbortSignal.any([signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)]),
  });
  await response.body?.cancel();
  return response.status === UNAUTHORIZED ? parseWwwAuthenticate(response.headers.get("www-authenticate")) : undefined;
}

/** The owner's own client, as Pi keeps one it registered: with it the login can be renewed. */
async function askForClient(label: string, redirectUrl: string, interaction: SignInInteraction) {
  const clientId = await askFilled(
    interaction,
    { type: "text", message: `Client id of your own app at ${label}. Its redirect address must be ${redirectUrl}` },
    "No client id was entered",
  );
  const clientSecret = await askFilled(
    interaction,
    { type: "secret", message: `Client secret of your own app at ${label}` },
    "No client secret was entered",
  );
  return { client_id: clientId, client_secret: clientSecret, redirect_uris: [redirectUrl] };
}

async function askFilled(interaction: SignInInteraction, question: SignInQuestion, refusalWhenEmpty: string): Promise<string> {
  const answer = (await interaction.ask(question)).trim();
  if (!answer) throw new SignInRefused(refusalWhenEmpty);
  return answer;
}

/** `fetch`, whose failures without an answer all reject with the error Pi takes as "no network". */
export async function fetchOrUnreachable(input: string | URL, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch {
    throw new Unreachable("The service could not be reached");
  }
}

/** Why Pi's sign-in failed, in words that quote neither an answer nor the service's reply. */
function refusal(cause: unknown, label: string, { ownClient }: BrowserSignIn): string {
  if (cause instanceof Unreachable) return `${label} could not be reached. Try again in a moment`;
  if (!(cause instanceof Error)) return `The sign-in to ${label} failed. Start it again`;

  const isPortTaken = (cause as NodeJS.ErrnoException).code === "EADDRINUSE";
  if (isPortTaken) return "Another program on gigachad's machine is waiting on the port of this sign-in. End it, then start again";
  // Pi forgets the state of a sign-in whose client the service refused, tries once more and fails on what is missing.
  const isClientRefused = /PKCE code verifier is stored/.test(cause.message);
  if (isClientRefused && ownClient) return `${label} did not accept the client id and secret. Check them, then start again`;

  const known = REFUSALS.find(([pattern]) => pattern.test(cause.message));
  return known ? known[1](label) : `${label} did not grant the sign-in. Start it again`;
}
