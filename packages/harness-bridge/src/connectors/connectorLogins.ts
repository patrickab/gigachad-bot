// What a harness offers for the logins of connectors (contract `wave-agent-library-specification-237`): one login per
// connector name and connection, kept by the harness adapter.
// - No implementation and no network here; nothing names a harness
// Works with `connector.ts` (what a login belongs to) and `logins/` (how the owner is asked while signing in).
import type { SignInInteraction } from "../logins/logins";
import type { Connector } from "./connector";

/** Where a harness keeps the logins of connectors; one per connector name and connection. */
export type ConnectorLogins = {
  /** What is stored; no network. `expired`: it cannot be renewed without the owner. */
  state(connector: Connector): Promise<"signed_in" | "signed_out" | "expired">;
  /** For a connector whose `signIn` is not `none`. Resolves and rejects as `LoginKind.signIn` does; a login stored before is replaced only once the new one is complete. */
  signIn(connector: Connector, interaction: SignInInteraction): Promise<void>;
  /** Does nothing when there is none. */
  signOut(connector: Connector): Promise<void>;
};
