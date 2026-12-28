// Connects the Jupyter library to the backend's Jupyter proxy, which behaves like a Jupyter server.
import { ServerConnection, ServiceManager } from "@jupyterlab/services"
import { getApiBase, deviceHeaders, apiWsUrl } from "@/lib/client"

export function createNotebookServiceManager(): ServiceManager {
  const baseUrl = `${getApiBase()}/jupyter/server/`
  const serverSettings = ServerConnection.makeSettings({
    baseUrl,
    wsUrl: apiWsUrl("/jupyter/server/"),
    // The library insists on a token, the proxy puts the real one in its place
    token: "proxied",
    appendToken: false,
    init: { credentials: "same-origin" },
    // The library calls `fetch` detached, which `window.fetch` refuses
    fetch: (input, init) => {
      const request = new Request(input, init)
      for (const [name, value] of Object.entries(deviceHeaders())) request.headers.set(name, value)
      return fetch(request)
    },
  })
  return new ServiceManager({ serverSettings })
}
