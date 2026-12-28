// Web worker that answers each routing request with the routes of its connections, in the order the requests come.
import { answerRequest, type RoutingRequest } from "./libavoidRouting"

self.onmessage = async ({ data }: MessageEvent<RoutingRequest>) => self.postMessage(await answerRequest(data))
