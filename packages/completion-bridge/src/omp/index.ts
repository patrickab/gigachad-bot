// Entry `completion-bridge/omp`: Anthropic chat completions through `omp auth-gateway`.
// - Why: OMP shapes subscription requests as its own client, which pi-ai alone does not.
// - Forwards the request and reads the answer as they are; no field is validated, added or dropped.
// - The gateway answers 200 to a stream before it asks the provider, so a provider's refusal of a streamed request
//   arrives as a role-only chunk and a `StreamFailure`, not as a rejection.
// - Each completion first asks whether the broker still listens: without it the gateway fails once its access token expires.
// - A gateway that refuses the connection never saw the request, so the services are started again and it is sent once more.
//   A connection lost later is not repeated: the provider may already have answered it.
// - Works with `services.ts` (finding, starting and stopping OMP) and `chunks.ts` (the SSE answer).
import { type Completer, CompletionError, type CompletionResult } from "../contract";
import { readChunks } from "./chunks";
import { findOmp, type OmpAddresses, type OmpEnvironment, OmpServices } from "./services";

export type { OmpAddresses };

export type OmpBridgeOptions = {
  /** `GENAI_HOST_OMP_BROKER_BIND` and `GENAI_HOST_OMP_GATEWAY_BIND` of the environment win over them. */
  addresses: OmpAddresses;
  /** Replaces `process.env`, for the services OMP starts too. */
  environment?: OmpEnvironment;
};

/** Settle like `promise`, but reject as soon as `signal` aborts; the work behind `promise` goes on. */
async function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  const aborted = Promise.withResolvers<never>();
  const rejectAborted = () => aborted.reject(signal.reason);
  signal.addEventListener("abort", rejectAborted, { once: true });
  try {
    return await Promise.race([promise, aborted.promise]);
  } finally {
    signal.removeEventListener("abort", rejectAborted);
  }
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function isConnectionRefused(error: unknown): boolean {
  return error instanceof Error && "code" in error && error.code === "ECONNREFUSED";
}

/** The gateway's non-2xx answer: its status, and its body whole when that is JSON. */
async function upstreamError(response: Response): Promise<CompletionError> {
  const text = await response.text();
  const body = parseJson(text) as { error?: { message?: unknown } } | null | undefined;
  const upstreamMessage = body?.error?.message;
  const message = typeof upstreamMessage === "string" ? upstreamMessage : text || `the OMP gateway answered ${response.status}`;
  return new CompletionError(response.status, message, body);
}

/** Completions through the OMP gateway, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`. */
export function createOmpBridge({ addresses, environment = process.env }: OmpBridgeOptions): Completer | undefined {
  const omp = findOmp(addresses, environment);
  if (!omp) return undefined;
  const services = new OmpServices(omp);

  return {
    async complete(request, signal): Promise<CompletionResult> {
      signal.throwIfAborted();
      const send = async (start: Promise<string>) => {
        const token = await untilAborted(start, signal);
        return fetch(`http://${omp.gatewayBind}/v1/chat/completions`, {
          method: "POST",
          headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
          body: JSON.stringify(request),
          signal,
        });
      };
      let start = services.start();
      await untilAborted(start, signal);
      // A gateway outlives its broker and still accepts, so only asking the broker's address finds it gone.
      if (!(await services.isBrokerListening())) start = services.restart(start);
      const response = await send(start).catch((error: unknown) => {
        if (signal.aborted || !isConnectionRefused(error)) throw error;
        return send(services.restart(start));
      });
      if (!response.ok) throw await upstreamError(response);
      if (!request.stream) return { type: "completion", completion: await response.json() };
      if (!response.body) throw new Error("the OMP gateway answered a stream without a body");
      return { type: "stream", chunks: readChunks(response.body, signal) };
    },
    close: () => services.stop(),
  };
}
