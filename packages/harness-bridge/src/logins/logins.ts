// The types by which one sign-in flow reaches everything that needs a login. No `Login`, `SignInInfo` or
// `SignInRefused` message holds an answer, a key or a token.

/** `<kind>:<name>`, e.g. `provider:anthropic`, `connector:notion`. */
export type LoginId = string & { readonly __loginId: unique symbol };

const LOGIN_KIND_PATTERN = /^[a-z]+$/;

export function loginId(kind: string, name: string): LoginId {
  if (!LOGIN_KIND_PATTERN.test(kind)) throw new Error(`A login kind is made of the letters a-z, got "${kind}"`);
  if (name === "") throw new Error(`A login of the kind ${kind} needs a name`);
  return `${kind}:${name}` as LoginId;
}

/** `browser`: a page to approve on. `device_code`: a code typed on another device. */
export type LoginMethod = "key" | "browser" | "device_code";

export type Login = {
  id: LoginId;
  label: string;
  /** `expired`: it cannot be renewed without the owner. */
  state: "signed_in" | "signed_out" | "expired";
  /** At least one, the preferred first. */
  methods: { method: LoginMethod; label: string }[];
  /** False when signed out, or signed in by something not kept here, such as an environment variable. */
  canSignOut: boolean;
  /** One sentence to show, e.g. where such a login comes from. */
  note: string | null;
};

export type LoginKind = {
  kind: string;
  /** No network, never starts a sign-in. */
  list(): Promise<Login[]>;
  /**
   * Resolves once the login is stored. Rejects with `SignInRefused`, or with `interaction.signal`'s abort; the login
   * stored before then stays, and nothing keeps listening.
   */
  signIn(name: string, method: LoginMethod, interaction: SignInInteraction): Promise<void>;
  /** Does nothing when there is none. */
  signOut(name: string): Promise<void>;
};

export type SignInInteraction = {
  signal: AbortSignal;
  /** Resolves to the owner's answer. `signal` withdraws only this question. */
  ask(question: SignInQuestion, signal?: AbortSignal): Promise<string>;
  show(info: SignInInfo): void;
};

/** `pasted_address`: a code, or the address the browser ended on. */
export type SignInQuestion =
  | { type: "text" | "secret" | "pasted_address"; message: string; placeholder?: string }
  | { type: "select"; message: string; options: { id: string; label: string; description?: string }[] };

export type SignInInfo =
  | { type: "page"; url: string; message?: string }
  | { type: "device_code"; code: string; url: string; expiresAt?: string }
  | { type: "progress"; message: string };

/** Its message is shown to the owner as it is, so it quotes neither an answer nor the service's raw reply. */
export class SignInRefused extends Error {}
