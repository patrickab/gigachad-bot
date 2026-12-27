// How a client starts a Pi service: the JSON argument `client.ts` passes to `service/main.ts`.
// Types only. Resolved paths are the client's duty: the service takes them as they are.

export type ServiceSettings = {
  /** Resolved path of Pi's agent dir. */
  agentDir: string;
  /** Resolved path of the directory of the session files the service serves; default `<agentDir>/sessions`. */
  sessionsDir?: string;
  /** Resolved path of the service's own state. */
  stateDir: string;
  /** Argv that runs Pi, without Pi's own arguments. */
  piCommand: string[];
  /** Where the machine's processes are read before each session write; default `/proc`. Tests pass one without processes. */
  processDirectory?: string;
  /** How long a turn asked to stop may go on before its Pi process is ended; default 30 s. */
  turnStopLimitMs?: number;
};

/** How a client starts a service: its settings plus what tests add. */
export type ServiceLaunch = ServiceSettings & {
  /** Absolute paths of modules (`extraModules.ts`) registered after the built-in ones. */
  extraModules?: string[];
  /** The protocol version the service reports; tests set an older one to see it replaced. */
  protocolVersion?: number;
};
