// What a harness must offer to keep the logins of connectors.
import type { SignInInteraction } from "../logins/logins";
import type { Connector } from "./connector";

/** One login per connector name and connection. */
export type ConnectorLogins = {
  /**
   * Reads what is stored, without network. `expired`: it cannot be renewed without the owner.
   * Rejects with `EngineError`, free of secrets, when it cannot be read.
   */
  state(connector: Connector): Promise<"signed_in" | "signed_out" | "expired">;
  /** For a connector with a sign-in. Rejects as `LoginKind.signIn` does; an earlier login stays until the new one is complete. */
  signIn(connector: Connector, interaction: SignInInteraction): Promise<void>;
  /** Does nothing when there is none. */
  signOut(connector: Connector): Promise<void>;
};
