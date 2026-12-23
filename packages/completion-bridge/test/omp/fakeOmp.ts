// A stand-in for the `omp` executable, run as a process of its own by the wrapper `ompHome.ts` writes.
// - `auth-broker token` prints a token after a log line; `auth-broker serve` listens
// - `auth-gateway serve` needs that token and the broker's address, writes `auth-gateway.token` and answers every completion
// - Each service leaves `<service>.pid` in the config dir; while `<service>.fails` exists there, it exits at once instead
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { GATEWAY_TOKEN, OWN_GATEWAY_COMPLETION } from "./ompHome";

const BROKER_TOKEN = "broker-token";

const home = process.env.PI_CONFIG_DIR!;
const [service, action, bindOption] = process.argv.slice(2);

function serve(answer: (request: Request) => Response): void {
  if (existsSync(join(home, `${service}.fails`))) process.exit(3);
  const [hostname, port] = bindOption!.replace("--bind=", "").split(":");
  writeFileSync(join(home, `${service}.pid`), String(process.pid));
  Bun.serve({ hostname, port: Number(port), fetch: answer });
}

function answerCompletion(request: Request): Response {
  const isAuthorized = request.headers.get("authorization") === `Bearer ${GATEWAY_TOKEN}`;
  return isAuthorized ? Response.json(OWN_GATEWAY_COMPLETION) : Response.json({ error: "unauthorized" }, { status: 401 });
}

if (service === "auth-broker" && action === "token") {
  console.log(`reading the token\n${BROKER_TOKEN}`);
} else if (service === "auth-broker" && action === "serve") {
  serve(() => new Response());
} else if (service === "auth-gateway" && action === "serve") {
  const isBrokerKnown = process.env.OMP_AUTH_BROKER_TOKEN === BROKER_TOKEN && process.env.OMP_AUTH_BROKER_URL?.startsWith("http://");
  if (!isBrokerKnown) throw new Error("auth-gateway was started without its broker");
  writeFileSync(join(home, "auth-gateway.token"), `${GATEWAY_TOKEN}\n`);
  serve(answerCompletion);
} else {
  throw new Error(`fake omp does not know: ${process.argv.slice(2).join(" ")}`);
}
