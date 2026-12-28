// How a client starts a Pi service: the JSON argument of the service process. All paths in it are resolved.

export type ServiceSettings = {
  /** Pi's agent dir. */
  agentDir: string;
  /** The directory of the session files the service serves; default `<agentDir>/sessions`. */
  sessionsDir?: string;
  /** The directory of the service's own state. */
  stateDir: string;
  /** Argv that runs Pi, without Pi's own arguments. */
  piCommand: string[];
  /** Where the machine's processes are read; default `/proc`. */
  processDirectory?: string;
  /** How long a turn asked to stop may go on before its Pi process is ended; default 30 s. */
  turnStopLimitMs?: number;
};

/** The settings plus what tests add. */
export type ServiceLaunch = ServiceSettings & {
  /** Paths of modules registered after the built-in ones. */
  extraModules?: string[];
  /** The protocol version the service reports instead of its own. */
  protocolVersion?: number;
};
