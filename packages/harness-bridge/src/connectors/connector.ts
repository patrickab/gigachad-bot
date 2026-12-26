// The definition of a connector (contract `connectors`): an MCP server defined once and named by agents, the check of
// unknown data as one, when two names or connections are the same, and where defined connectors come from.
// - A definition never holds a secret; `parseConnector` answers the known fields alone
// - No network and no login code; nothing here names a harness
// Works with `library/`, whose library stores connectors and is a `ConnectorSource`.
import { isDeepStrictEqual } from "node:util";
import { EngineError } from "../contract";
import { isPlainObject } from "../values";

export type Connector = {
  /** `[A-Za-z0-9_-]+`; names that differ only in `-` and `_` are the same name. */
  name: string;
  /** Shown to people, e.g. `Notion`. */
  label: string;
  /** One sentence of what it offers; agents and people read it. May be empty. */
  description: string;
  connection: ConnectorConnection;
  signIn: ConnectorSignIn;
};

/** `http` is streamable HTTP. `headers` and `env` hold no secret. */
export type ConnectorConnection =
  | { type: "http"; url: string; headers?: Record<string, string> }
  | { type: "stdio"; command: string; args: string[]; env?: Record<string, string> };

export type ConnectorSignIn =
  | { type: "none" }
  /** The key goes into this header (`<prefix><key>`) or, for stdio, into this environment variable. */
  | { type: "key"; header: string; prefix: string }
  | { type: "key"; environmentVariable: string }
  /**
   * http only. `ownClient`: the service does not let apps register themselves, so signing in also asks for the owner's
   * client id and secret.
   */
  | { type: "browser"; scopes?: string[]; ownClient?: { callbackPort?: number } };

/** Where defined connectors come from. */
export type ConnectorSource = {
  /** The current version of each. */
  listConnectors(): Promise<Connector[]>;
  /** null: unknown. A given version stays readable after an update or a removal. */
  findConnector(ref: { name: string; version?: string }): Promise<Connector | null>;
};

const CONNECTOR_NAME = /^[A-Za-z0-9_-]+$/;
const HIGHEST_PORT = 65535;

type ConnectionType = ConnectorConnection["type"];

/** `value` as a connector; rejects with `EngineError` `invalid_input` naming every problem. */
export function parseConnector(value: unknown): Connector {
  if (!isPlainObject(value)) throw new EngineError("invalid_input", "A connector must be an object");
  const { name, label, description } = value;
  const problems: string[] = [];

  const isValidName = typeof name === "string" && CONNECTOR_NAME.test(name);
  if (!isValidName) problems.push("name: must consist of letters, digits, `_` and `-`");
  if (!isFilledString(label)) problems.push("label: must be a non-empty string");
  if (typeof description !== "string") problems.push("description: must be a string");
  const connection = parseConnection(value.connection, problems);
  const signIn = parseSignIn(value.signIn, connection?.type, problems);

  if (problems.length > 0) throw new EngineError("invalid_input", `Invalid connector: ${problems.join("; ")}`);
  return { name, label, description, connection, signIn } as Connector;
}

/** Same server: equal connection, no headers or environment counting as empty ones. */
export function sameConnection(left: Connector, right: Connector): boolean {
  return isDeepStrictEqual(comparable(left.connection), comparable(right.connection));
}

/** Whether two connector names are the same name: those that differ only in `-` and `_` are. */
export function isSameConnectorName(left: string, right: string): boolean {
  return left.replaceAll("_", "-") === right.replaceAll("_", "-");
}

function comparable(connection: ConnectorConnection): ConnectorConnection {
  if (connection.type === "http") return { ...connection, headers: connection.headers ?? {} };
  return { ...connection, env: connection.env ?? {} };
}

/** undefined: not of a known type. Otherwise the answer counts only when no problem was added. */
function parseConnection(value: unknown, problems: string[]): ConnectorConnection | undefined {
  const type = isPlainObject(value) ? value.type : undefined;
  if (!isPlainObject(value) || (type !== "http" && type !== "stdio")) {
    const reason = type === "sse" ? "sse is not supported" : "unknown type";
    problems.push(`connection: ${reason}, must be of type http or stdio`);
    return undefined;
  }
  if (type === "http") {
    const { url, headers } = value;
    if (!isHttpAddress(url)) problems.push("connection.url: must be an http or https address");
    checkStringRecord("connection.headers", headers, problems);
    return { type, url, ...(headers !== undefined && { headers }) } as ConnectorConnection;
  }
  const { command, args, env } = value;
  if (!isFilledString(command)) problems.push("connection.command: must be a non-empty string");
  if (!isStringList(args)) problems.push("connection.args: must be a list of strings");
  checkStringRecord("connection.env", env, problems);
  return { type, command, args, ...(env !== undefined && { env }) } as ConnectorConnection;
}

/** The answer counts only when no problem was added. Without a `connectionType` the fit to it is not checked. */
function parseSignIn(value: unknown, connectionType: ConnectionType | undefined, problems: string[]): ConnectorSignIn {
  const signIn = isPlainObject(value) ? value : {};
  switch (signIn.type) {
    case "none":
      return { type: "none" };
    case "key":
      return parseKeySignIn(signIn, connectionType, problems);
    case "browser":
      return parseBrowserSignIn(signIn, connectionType, problems);
    default:
      problems.push("signIn: must be of type none, key or browser");
      return { type: "none" };
  }
}

function parseKeySignIn(
  signIn: Record<string, unknown>,
  connectionType: ConnectionType | undefined,
  problems: string[],
): ConnectorSignIn {
  const { header, prefix, environmentVariable } = signIn;
  const isHeaderKey = header !== undefined || prefix !== undefined;
  const isEnvironmentKey = environmentVariable !== undefined;

  if (isHeaderKey === isEnvironmentKey) {
    problems.push("signIn: a key needs either header and prefix, or environmentVariable");
    return { type: "none" };
  }
  if (isHeaderKey) {
    if (!isFilledString(header)) problems.push("signIn.header: must be a non-empty string");
    if (typeof prefix !== "string") problems.push("signIn.prefix: must be a string");
    if (connectionType === "stdio") problems.push("signIn.header: a stdio connection takes a key by environmentVariable");
    return { type: "key", header, prefix } as ConnectorSignIn;
  }
  if (!isFilledString(environmentVariable)) problems.push("signIn.environmentVariable: must be a non-empty string");
  if (connectionType === "http") problems.push("signIn.environmentVariable: an http connection takes a key by header");
  return { type: "key", environmentVariable } as ConnectorSignIn;
}

function parseBrowserSignIn(
  signIn: Record<string, unknown>,
  connectionType: ConnectionType | undefined,
  problems: string[],
): ConnectorSignIn {
  const { scopes, ownClient } = signIn;
  if (connectionType === "stdio") problems.push("signIn: a browser sign-in needs an http connection");
  if (scopes !== undefined && !isStringList(scopes)) problems.push("signIn.scopes: must be a list of strings");

  const callbackPort = isPlainObject(ownClient) ? ownClient.callbackPort : undefined;
  if (ownClient !== undefined && !isPlainObject(ownClient)) problems.push("signIn.ownClient: must be an object");
  if (callbackPort !== undefined && !isPort(callbackPort)) {
    problems.push(`signIn.ownClient.callbackPort: must be a port from 1 to ${HIGHEST_PORT}`);
  }
  return {
    type: "browser",
    ...(scopes !== undefined && { scopes }),
    ...(ownClient !== undefined && { ownClient: callbackPort === undefined ? {} : { callbackPort } }),
  } as ConnectorSignIn;
}

function checkStringRecord(field: string, value: unknown, problems: string[]): void {
  const isStringRecord = isPlainObject(value) && isStringList(Object.values(value));
  if (value !== undefined && !isStringRecord) problems.push(`${field}: must map names to strings`);
}

function isHttpAddress(value: unknown): boolean {
  if (typeof value !== "string") return false;
  const protocol = URL.parse(value)?.protocol;
  return protocol === "http:" || protocol === "https:";
}

function isPort(value: unknown): boolean {
  return typeof value === "number" && Number.isInteger(value) && value >= 1 && value <= HIGHEST_PORT;
}

function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}
