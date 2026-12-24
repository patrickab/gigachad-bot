/** Absolute path of the `gateway-provider` Pi extension that points a Pi child at this genai-host's `/v1`. */
import { resolve } from "node:path";

export const GATEWAY_EXTENSION = resolve(import.meta.dir, "../../extensions/gateway-provider.ts");
