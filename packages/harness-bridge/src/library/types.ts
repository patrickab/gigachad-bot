// Public types of the library: what the owner installed, the operations on it and the outside agent formats it reads.
import type { AgentSource, GeneralAgent } from "../agents/types";
import type { Connector, ConnectorSource } from "../connectors/connector";

export type LibraryItemKind = "agent" | "skill" | "connector";

/** `catalogue` and `entry` together identify an item over its versions. */
export type LibraryOrigin = {
  /** Stable id of the source, e.g. `anthropic-plugins`; `address` for a connector added by its address. */
  catalogue: string;
  /** The item's stable name in it. */
  entry: string;
  /** Fixes the content, e.g. a commit; any non-empty string, compared with === only. */
  version: string;
  /** Shown to people, e.g. `anthropics/skills`. */
  label: string;
  /** A page about it. */
  url: string | null;
};

/** `path`: absolute; an agent file, a bundle folder or a folder holding SKILL.md. */
export type InstallContent =
  | { kind: "agent"; path: string }
  | { kind: "skill"; path: string }
  | { kind: "connector"; connector: Connector };

export type LibraryItem = {
  /** Opaque, stable over updates. */
  id: string;
  kind: LibraryItemKind;
  /** Skill and connector: the name agents use; unique per kind. */
  name: string;
  description: string;
  /** Of the current version. */
  origin: LibraryOrigin;
  /** What a bundle brought along; empty otherwise. */
  contains: { skills: string[]; connectors: string[] };
  /** Fields of the outside format without effect here, each with a sentence to show. */
  unapplied: { field: string; text: string }[];
  /** Set for a connector that needs a login: its `LoginId`. */
  login: string | null;
  /** Set for an agent: its AgentId. */
  agent: string | null;
};

export type Library = AgentSource &
  ConnectorSource & {
    list(): Promise<LibraryItem[]>;
    /** What installing would give, without writing anything. */
    preview(content: InstallContent, origin: LibraryOrigin): Promise<Omit<LibraryItem, "id">>;
    /** Installs, or updates the item of the same kind, catalogue and entry. The same version again changes nothing. */
    install(content: InstallContent, origin: LibraryOrigin): Promise<LibraryItem>;
    /** Rejects `not_found` for an unknown id. */
    remove(id: string): Promise<void>;
  };

export type AgentFormat = {
  id: string;
  /** null: `path` is not of this format. Throws `EngineError` `invalid_input` when it is but cannot be used. */
  read(path: string): Promise<{
    /** Its skills and connectors name those below. */
    agent: GeneralAgent;
    skills: { name: string; path: string }[];
    connectors: Connector[];
    unapplied: { field: string; text: string }[];
  } | null>;
};
