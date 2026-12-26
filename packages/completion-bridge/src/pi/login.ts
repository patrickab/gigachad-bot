// Signing in to a further Claude subscription without touching the login Pi uses.
// - Consumes Pi's copy-code flow for Anthropic, over a credential store in memory: `auth.json` is neither read nor written.
// - Provides `startClaudeLogin` (the page to sign in on) and `finishClaudeLogin` (the login for the code that page shows).
//   The latest few sign-ins are held in memory, each for one code: a page opened earlier (reopened dialog, second tab)
//   still works, since its code names its sign-in.
import { InMemoryCredentialStore, type OAuthCredential } from "@earendil-works/pi-ai";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";

type SignIn = { enterCode: (code: string) => void; login: Promise<OAuthCredential>; cancel: () => void };

const MAX_SIGN_INS = 5;

/** The open sign-ins by the state their page's code carries, oldest first. */
const signIns = new Map<string, SignIn>();

/** Why a sign-in ended without a login, in words that quote neither the code nor the provider's answer. */
export class ClaudeLoginRefused extends Error {}

/** Starts a sign-in and answers the address of Anthropic's page for it. */
export async function startClaudeLogin(): Promise<string> {
  const runtime = await ModelRuntime.create({
    credentials: new InMemoryCredentialStore(),
    modelsPath: null,
    allowModelNetwork: false,
    refreshOnCreate: false,
  });
  const abort = new AbortController();
  const code = Promise.withResolvers<string>();
  const page = Promise.withResolvers<string>();
  abort.signal.addEventListener("abort", () => code.reject(new Error("The sign-in was replaced by newer ones")));
  const login = runtime
    .login("anthropic", "oauth", {
      signal: abort.signal,
      prompt: async (prompt) => (prompt.type === "select" ? "copy_code" : code.promise),
      notify: (event) => {
        if (event.type === "auth_url") page.resolve(event.url);
      },
    })
    .then((credential) => {
      if (credential.type !== "oauth") throw new Error("Anthropic answered no subscription login");
      return credential;
    });
  login.catch(page.reject); // Also keeps a sign-in nobody finishes from being an unhandled rejection
  code.promise.catch(() => {});
  const url = await page.promise;
  const state = new URL(url).searchParams.get("state");
  if (!state) throw new Error("The sign-in page has no state");
  signIns.set(state, { enterCode: code.resolve, login, cancel: () => abort.abort() });
  for (const [oldest, signIn] of signIns) {
    if (signIns.size <= MAX_SIGN_INS) break;
    signIns.delete(oldest);
    signIn.cancel();
  }
  return url;
}

/** The login for `code`, as the page of a started sign-in shows it; a code without its state belongs to the latest one. */
export async function finishClaudeLogin(code: string): Promise<OAuthCredential> {
  const state = code.trim().split("#")[1] ?? [...signIns.keys()].at(-1);
  const signIn = state === undefined ? undefined : signIns.get(state);
  if (state === undefined || !signIn) throw new ClaudeLoginRefused("This code is from an outdated sign-in page. Open the link again for a new one");
  signIns.delete(state);
  signIn.enterCode(code);
  try {
    return await signIn.login;
  } catch (cause) {
    throw new ClaudeLoginRefused(refusal(cause));
  }
}

function refusal(cause: unknown): string {
  const words = messages(cause);
  const status = /\bstatus=(\d{3})\b/.exec(words)?.[1];
  const reason = /"(?:error|type)":\s*"([a-z_]*_[a-z_]*)"/.exec(words)?.[1];
  if (status === "429") return "Anthropic takes no more sign-ins for now (429). Wait a few minutes, then open the link again";
  if (status) return `Anthropic did not accept the code (${[status, reason].filter(Boolean).join(" ")}). Open the link again for a new one`;
  return "Anthropic could not be reached to check the code. Open the link again for a new one";
}

function messages(cause: unknown): string {
  return cause instanceof Error ? `${cause.message} ${messages(cause.cause)}` : "";
}
