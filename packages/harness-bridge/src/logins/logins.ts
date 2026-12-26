// Login kinds (contract `sign-in`): how one sign-in flow reaches everything that needs a login, whichever service it is for.
// - Provides the types a kind implements (`LoginKind`) and a flow offers it (`SignInInteraction`), `loginId` and
//   `SignInRefused`. Harness-neutral: a kind over a harness's own logins lies in that harness's adapter.
// - Invariant: no `Login`, `SignInInfo` or `SignInRefused` message ever holds an answer, a key or a token.

/** `<kind>:<name>`, e.g. `provider:anthropic`, `connector:notion`. Built only by `loginId`. */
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
  /** False when there is nothing to sign out: signed out, or signed in by something not kept here, such as an environment variable. */
  canSignOut: boolean;
  /** One sentence to show, e.g. where such a login comes from. */
  note: string | null;
};

export type LoginKind = {
  kind: string;
  /** Everything of this kind that can be signed in to. No network, never starts a sign-in. */
  list(): Promise<Login[]>;
  /**
   * Resolves once the login is stored. Rejects with `SignInRefused`, or with `interaction.signal`'s abort; the login
   * stored before then stays, and nothing keeps listening.
   */
  signIn(name: string, method: LoginMethod, interaction: SignInInteraction): Promise<void>;
  /** Removes the stored login; does nothing when there is none. */
  signOut(name: string): Promise<void>;
};

export type SignInInteraction = {
  signal: AbortSignal;
  /**
   * Asks the owner and resolves to the answer. `signal` withdraws only this question: the way to wait for a pasted
   * address and a browser callback at once.
   */
  ask(question: SignInQuestion, signal?: AbortSignal): Promise<string>;
  show(info: SignInInfo): void;
};

/** `secret` is masked; `pasted_address` is a code, or the address the browser ended on. */
export type SignInQuestion =
  | { type: "text" | "secret" | "pasted_address"; message: string; placeholder?: string }
  | { type: "select"; message: string; options: { id: string; label: string; description?: string }[] };

/** `page` is opened by the owner, on any machine. */
export type SignInInfo =
  | { type: "page"; url: string; message?: string }
  | { type: "device_code"; code: string; url: string; expiresAt?: string }
  | { type: "progress"; message: string };

/** Why a sign-in ended without a login. The message is shown to the owner as it is and quotes neither an answer nor the service's raw reply. */
export class SignInRefused extends Error {}
