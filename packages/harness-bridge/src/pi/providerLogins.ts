// The login kinds over Pi's model providers (contracts `sign-in`, `pi-provider-logins`, `claude-account`): `provider`,
// signing in to and out of them, and `claude`, signing in to a further Claude subscription.
// - Consumes Pi's `ModelRuntime` over the agent dir's `auth.json` and `models.json`. A runtime is built per call, so a
//   login made in a terminal Pi shows at the next `list`; Pi stores one under its own file lock.
// - Provides `providerLogins` and `claudeAccountLogin`, which signs in over a credential store in memory, so `auth.json`
//   is neither read nor written, and hands the login to its caller's `store`. Pi's SDK loads with the first call, never
//   with the import: every engine client imports this module through `harness-bridge/pi`.
// - Trap: Pi's error texts can quote the pasted code or a token endpoint's raw reply. They only choose one of the
//   sentences of `refusal`, and are neither passed on, set as a `cause` nor logged.
import { join } from "node:path";

import type { AuthEvent, AuthPrompt, AuthType, Credential, CredentialStore, OAuthCredential, Provider } from "@earendil-works/pi-ai";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import {
  loginId,
  piAgentDir,
  SignInRefused,
  type Login,
  type LoginKind,
  type LoginMethod,
  type SignInInfo,
  type SignInInteraction,
  type SignInQuestion,
} from "harness-bridge";

const KIND = "provider";
const CLAUDE_KIND = "claude";
const CLAUDE_ACCOUNT = "account";
const CLAUDE_PROVIDER = { id: "anthropic", name: "Anthropic" };
const CLAUDE_PAGE_MESSAGE =
  "Sign in and paste the code the page shows. The page takes the account your browser is signed in to: for another one, copy the link into a private window.";

/** The ways Pi signs in to a provider's subscription, which Pi itself tells only once a sign-in runs; others: browser only. */
const SUBSCRIPTION_METHODS: Record<string, LoginMethod[]> = {
  "github-copilot": ["device_code"],
  "kimi-coding": ["device_code"],
  meta: ["device_code"],
  xai: ["device_code"],
  "openai-codex": ["browser", "device_code"],
  radius: ["browser", "device_code"],
};

/**
 * The options by which Pi's sign-ins ask for the way that `method` already names, the preferred first. `copy_code`
 * shows a code on the service's page, so it needs no callback to this machine.
 */
const OPTIONS_OF_METHOD: Record<LoginMethod, string[]> = {
  key: [],
  browser: ["copy_code", "browser"],
  device_code: ["device_code", "device-code"],
};

/** Pi's one question of a sign-in with a key that a blank answer answers: Bedrock's wait for its credential chain. */
const CONFIRMATION_MESSAGE = /press Enter to continue/i;

/** What the owner reads for a failure of Pi's sign-in, by what its error text says. */
const REFUSALS: [cause: RegExp, sentence: (label: string) => string][] = [
  [/state mismatch/i, () => "This code or address belongs to another sign-in. Start again and use the page shown then"],
  [
    /missing authorization code|missing oauth state|expected the full address|full callback URL|callback URL must start|parsed as a URL|invalid URL/i,
    () => "No sign-in code was found in the answer. Start again and paste the whole code or address",
  ],
  [/invalid GitHub Enterprise/i, () => "This is not the address of a GitHub Enterprise server"],
  [/port \d+ is in use/i, () => "Another program on gigachad's machine is waiting for the same sign-in. End it, then start again"],
  [/timed out|device code expired|expired_token/i, () => "The sign-in was not completed in time. Start it again"],
  [/was denied|was canceled|access_denied|authorization failed/i, (label) => `${label} did not grant the sign-in`],
  [/credential store/i, () => "The login could not be saved. The one stored before is unchanged"],
];

export function providerLogins({ agentDir = piAgentDir() }: { agentDir?: string } = {}): LoginKind {
  const authPath = join(agentDir, "auth.json");
  const modelsPath = join(agentDir, "models.json");

  async function createRuntime(refreshOnCreate: boolean): Promise<ModelRuntime> {
    const { ModelRuntime } = await import("@earendil-works/pi-coding-agent");
    return ModelRuntime.create({ authPath, modelsPath, allowModelNetwork: false, refreshOnCreate });
  }

  return {
    kind: KIND,

    async list() {
      const { readStoredCredential } = await import("@earendil-works/pi-coding-agent");
      const runtime = await createRuntime(true); // The refresh is what fills in the state of each provider
      const providers = (await piProviders()).filter((provider) => loginMethods(provider).length > 0);
      return providers.map((provider) => providerLogin(provider, runtime, readStoredCredential(provider.id, authPath)));
    },

    async signIn(name, method, interaction) {
      const { SettingsManager } = await import("@earendil-works/pi-coding-agent");
      const provider = (await piProviders()).find(({ id }) => id === name);
      if (!provider) throw new SignInRefused("Pi has no such model provider");
      await signInThroughPi(await createRuntime(false), provider, method, interaction, {
        getDeviceId: () => SettingsManager.create(agentDir, agentDir).getOrCreateDeviceId(),
      });
    },

    async signOut(name) {
      const { CredentialSynchronizationError } = await import("@earendil-works/pi-coding-agent");
      const runtime = await createRuntime(false);
      const stored = await runtime.listCredentials();
      if (!stored.some(({ providerId }) => providerId === name)) return;
      await runtime.logout(name).catch((cause) => {
        const isRemoved = cause instanceof CredentialSynchronizationError;
        if (!isRemoved) throw cause;
      });
    },
  };
}

/** Kind `claude`, one login `account`: signs in to a further Claude subscription and hands the login to `store`. */
export function claudeAccountLogin(store: (credential: OAuthCredential) => Promise<void>): LoginKind {
  return {
    kind: CLAUDE_KIND,

    async list() {
      return [
        {
          id: loginId(CLAUDE_KIND, CLAUDE_ACCOUNT),
          label: "Claude account",
          state: "signed_out",
          methods: [{ method: "browser", label: "Sign in on claude.ai" }],
          canSignOut: false,
          note: null,
        },
      ];
    },

    async signIn(_name, method, interaction) {
      const { InMemoryCredentialStore } = await import("@earendil-works/pi-ai");
      const credentials = new InMemoryCredentialStore();
      const runtime = await createDetachedRuntime(credentials);
      await signInThroughPi(runtime, CLAUDE_PROVIDER, method, {
        ...interaction,
        show: (info) => interaction.show(info.type === "page" ? { ...info, message: CLAUDE_PAGE_MESSAGE } : info),
      });
      const credential = await credentials.read(CLAUDE_PROVIDER.id);
      if (credential?.type !== "oauth") throw new SignInRefused("Anthropic answered no subscription login");
      interaction.signal.throwIfAborted();
      await store(credential);
    },

    async signOut() {},
  };
}

/** A runtime over `credentials` that knows Pi's own providers only and reads none of the agent dir's files. */
async function createDetachedRuntime(credentials: CredentialStore): Promise<ModelRuntime> {
  const { ModelRuntime } = await import("@earendil-works/pi-coding-agent");
  return ModelRuntime.create({ credentials, modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
}

/** Signs `runtime` in to `provider`, rejecting with `SignInRefused` or the signal's abort. */
async function signInThroughPi(
  runtime: ModelRuntime,
  provider: { id: string; name: string },
  method: LoginMethod,
  interaction: SignInInteraction,
  loginOptions?: Parameters<ModelRuntime["login"]>[3],
): Promise<void> {
  const { CredentialSynchronizationError } = await import("@earendil-works/pi-coding-agent");
  const authType: AuthType = method === "key" ? "api_key" : "oauth";
  try {
    await runtime.login(provider.id, authType, piInteraction(method, interaction), loginOptions);
  } catch (cause) {
    const isStored = cause instanceof CredentialSynchronizationError;
    if (isStored) return;
    interaction.signal.throwIfAborted();
    throw cause instanceof SignInRefused ? cause : new SignInRefused(refusal(cause, provider.name));
  }
}

/** Pi's own providers, without those only `models.json` defines, for which Pi would make up a sign-in with a key. */
async function piProviders(): Promise<readonly Provider[]> {
  const { InMemoryCredentialStore } = await import("@earendil-works/pi-ai");
  const runtime = await createDetachedRuntime(new InMemoryCredentialStore());
  return runtime.getProviders();
}

function loginMethods({ id, auth }: Provider): Login["methods"] {
  const methods: Login["methods"] = [];
  if (auth.oauth) {
    const label = auth.oauth.loginLabel ?? auth.oauth.name;
    for (const method of SUBSCRIPTION_METHODS[id] ?? ["browser"]) {
      methods.push({ method, label: method === "device_code" ? `${label}, with a code` : label });
    }
  }
  if (auth.apiKey?.login) methods.push({ method: "key", label: auth.apiKey.name });
  return methods;
}

function providerLogin(provider: Provider, runtime: ModelRuntime, credential: Credential | undefined): Login {
  const status = runtime.getProviderAuthStatus(provider.id);
  const isStored = status.source === "stored";
  const login = { id: loginId(KIND, provider.id), label: provider.name, methods: loginMethods(provider), canSignOut: isStored };
  if (isStored && isEnded(credential)) return { ...login, state: "expired", note: null };
  if (isStored) {
    return { ...login, state: "signed_in", note: status.configured ? null : "The stored login is incomplete, so Pi cannot use it" };
  }
  if (!status.configured) return { ...login, state: "signed_out", note: null };
  const isFromModelsFile = status.source === "models_json_key" || status.source === "models_json_command";
  const origin = isFromModelsFile ? "Pi's models.json" : `gigachad's environment (${status.label})`;
  return { ...login, state: "signed_in", note: `Comes from ${origin}` };
}

function isEnded(credential: Credential | undefined): boolean {
  return credential?.type === "oauth" && credential.expires <= Date.now() && !credential.refresh;
}

/** Pi's view of `interaction`. A question for the way to sign in is answered from `method`, any other goes to the owner. */
function piInteraction(method: LoginMethod, interaction: SignInInteraction): Parameters<ModelRuntime["login"]>[2] {
  return {
    signal: interaction.signal,
    async prompt(prompt) {
      if (prompt.type === "select") {
        const optionIds = prompt.options.map(({ id }) => id);
        const optionOfMethod = OPTIONS_OF_METHOD[method].find((id) => optionIds.includes(id));
        if (optionOfMethod) return optionOfMethod;
      }
      const answer = await interaction.ask(signInQuestion(prompt), prompt.signal);
      if (!isRequired(prompt, method)) return answer;
      const value = answer.trim();
      if (!value) throw new SignInRefused(prompt.type === "secret" ? "No key was entered" : "A field was left empty. Start again and fill it in");
      return value;
    },
    notify: (event) => interaction.show(signInInfo(event)),
  };
}

/** Whether a blank answer would have Pi store a login that lacks something. A subscription's question may be optional. */
function isRequired(prompt: AuthPrompt, method: LoginMethod): boolean {
  if (prompt.type === "secret") return true;
  return method === "key" && prompt.type === "text" && !CONFIRMATION_MESSAGE.test(prompt.message);
}

function signInQuestion(prompt: AuthPrompt): SignInQuestion {
  if (prompt.type === "select") return { type: "select", message: prompt.message, options: [...prompt.options] };
  const type = prompt.type === "manual_code" ? "pasted_address" : prompt.type;
  return { type, message: prompt.message, placeholder: prompt.placeholder };
}

function signInInfo(event: AuthEvent): SignInInfo {
  switch (event.type) {
    case "auth_url":
      // Without Pi's instructions, which speak of a browser window that does not open here
      return { type: "page", url: event.url };
    case "device_code": {
      const { userCode, verificationUri, expiresInSeconds } = event;
      const expiresAt = expiresInSeconds === undefined ? undefined : new Date(Date.now() + expiresInSeconds * 1000).toISOString();
      return { type: "device_code", code: userCode, url: verificationUri, expiresAt };
    }
    case "info":
      return { type: "progress", message: [event.message, ...(event.links ?? []).map(({ url }) => url)].join(" ") };
    case "progress":
      return event;
  }
}

/** Why Pi's sign-in failed, in words that quote neither an answer nor the service's reply. */
function refusal(cause: unknown, label: string): string {
  const words = errorTexts(cause);
  const known = REFUSALS.find(([pattern]) => pattern.test(words));
  if (known) return known[1](label);
  const status = /(?:status[= ]|HTTP |\()([45]\d{2})\b/.exec(words)?.[1];
  if (status === "429") return `${label} takes no more sign-ins for now (429). Wait a few minutes, then start again`;
  if (status) return `${label} did not accept the sign-in (${status}). Start it again`;
  return `The sign-in to ${label} failed. Start it again`;
}

function errorTexts(cause: unknown): string {
  return cause instanceof Error ? `${cause.message} ${errorTexts(cause.cause)}` : "";
}
