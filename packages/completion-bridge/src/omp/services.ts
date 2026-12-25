// The two OMP services completions run through: `omp auth-broker` (holds the credentials) and `omp auth-gateway` (serves them).
// - Both start on first use; a service already listening on its port is reused, never stopped.
// - A service can end on its own, a reused one with the process that started it: `restart` then starts what is missing.
// - Their addresses come from the caller; `GENAI_HOST_OMP_BROKER_BIND` and `GENAI_HOST_OMP_GATEWAY_BIND` win over them.
// - Consumes the `omp` binary and its credential store: `agent/agent.db` and `auth-gateway.token` (written by the gateway).
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const STARTUP_TIMEOUT_MS = 120_000;
const STARTUP_POLL_MS = 250;

/** The variables OMP is found and configured by; the services inherit them all. */
export type OmpEnvironment = Record<string, string | undefined>;

/** Where the two services listen, each as `<host>:<port>`. */
export type OmpAddresses = { broker: string; gateway: string };

export type OmpInstallation = {
  executable: string;
  gatewayTokenPath: string;
  /** `<host>:<port>` */
  brokerBind: string;
  /** `<host>:<port>` */
  gatewayBind: string;
  environment: OmpEnvironment;
};

/** The installed OMP, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`. */
export function findOmp(addresses: OmpAddresses, environment: OmpEnvironment): OmpInstallation | undefined {
  if (environment.GENAI_HOST_OMP_GATEWAY === "0") return undefined;
  const executable = Bun.which("omp", { PATH: environment.PATH ?? "" });
  const home = environment.PI_CONFIG_DIR ?? join(homedir(), ".omp");
  if (!executable || !existsSync(join(home, "agent", "agent.db"))) return undefined;
  return {
    executable,
    gatewayTokenPath: join(home, "auth-gateway.token"),
    brokerBind: environment.GENAI_HOST_OMP_BROKER_BIND ?? addresses.broker,
    gatewayBind: environment.GENAI_HOST_OMP_GATEWAY_BIND ?? addresses.gateway,
    environment,
  };
}

async function isListening(bind: string): Promise<boolean> {
  const [hostname, port] = bind.split(":");
  try {
    const socket = await Bun.connect({ hostname: hostname!, port: Number(port), socket: { data() {} } });
    socket.end();
    return true;
  } catch {
    return false;
  }
}

export class OmpServices {
  private readonly ownServices: Bun.Subprocess[] = [];
  private gatewayToken: Promise<string> | undefined;
  private isStopped = false;

  constructor(private readonly omp: OmpInstallation) {}

  /** Both services running, resolved to the gateway's bearer token. A failed start is retried by the next call. */
  start(): Promise<string> {
    this.gatewayToken ??= this.startServices().catch((error) => {
      this.gatewayToken = undefined;
      throw error;
    });
    return this.gatewayToken;
  }

  isBrokerListening(): Promise<boolean> {
    return isListening(this.omp.brokerBind);
  }

  /** Start again after a service of `lostStart` went away; callers that lost the same start share one new start. */
  restart(lostStart: Promise<string>): Promise<string> {
    if (this.gatewayToken === lostStart) this.gatewayToken = undefined;
    return this.start();
  }

  /** Stop the services this instance started, a start in progress included. */
  stop(): void {
    this.isStopped = true;
    for (const service of this.ownServices.splice(0)) service.kill("SIGTERM");
  }

  private async startServices(): Promise<string> {
    const { brokerBind, gatewayBind, gatewayTokenPath } = this.omp;
    await this.ensureService("auth-broker", brokerBind, {});
    await this.ensureService("auth-gateway", gatewayBind, {
      OMP_AUTH_BROKER_URL: `http://${brokerBind}`,
      OMP_AUTH_BROKER_TOKEN: await this.brokerToken(),
    });
    // Another process that shuts down ends both services at once: its broker can still have answered above and be gone now.
    await this.ensureService("auth-broker", brokerBind, {});
    return (await Bun.file(gatewayTokenPath).text()).trim();
  }

  /** Start `omp <service> serve` unless `bind` already answers, and wait until it does or the child exits. */
  private async ensureService(service: string, bind: string, extraEnvironment: Record<string, string>): Promise<void> {
    if (await isListening(bind)) return;
    if (this.isStopped) throw new Error(`omp ${service} not started: the bridge is closed`);
    const child = Bun.spawn([this.omp.executable, service, "serve", `--bind=${bind}`], {
      env: { ...this.omp.environment, ...extraEnvironment },
      stdout: "inherit",
      stderr: "inherit",
    });
    this.ownServices.push(child);
    const deadline = Date.now() + STARTUP_TIMEOUT_MS;
    while (Date.now() < deadline) {
      const hasExited = child.exitCode !== null || child.signalCode !== null;
      // Asked after the exit check: a racing instance that won the port makes our own child exit.
      if (await isListening(bind)) return;
      if (hasExited) throw new Error(`omp ${service} exited during startup (code ${child.exitCode ?? child.signalCode})`);
      await Bun.sleep(STARTUP_POLL_MS);
    }
    child.kill();
    throw new Error(`omp ${service} did not answer on ${bind}`);
  }

  private async brokerToken(): Promise<string> {
    const child = Bun.spawn([this.omp.executable, "auth-broker", "token"], {
      env: this.omp.environment,
      stdout: "pipe",
      stderr: "inherit",
    });
    const output = await new Response(child.stdout).text();
    if ((await child.exited) !== 0) throw new Error("omp auth-broker token failed");
    return output.trim().split("\n").at(-1) ?? "";
  }
}
