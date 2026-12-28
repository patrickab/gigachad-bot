import { createServer } from "node:net"
import type { AddressInfo } from "node:net"
import { afterAll, beforeAll, describe, expect, it } from "vitest"
import { browserClientPlatform } from "@/lib/clientSetup"

// Stands for a backend of this machine that would answer: the development one may not be running
let connectionCount = 0
const listeningBackend = createServer((socket) => {
  connectionCount += 1
  socket.destroy()
})
let listeningBase = ""

beforeAll(async () => {
  await new Promise<void>((resolve) => listeningBackend.listen(0, "127.0.0.1", resolve))
  listeningBase = `http://127.0.0.1:${(listeningBackend.address() as AddressInfo).port}/api`
})
afterAll(() => { listeningBackend.close() })

/** How a live connection ends: whether it ever opened. */
function connectLive(apiBase: string): Promise<"opened" | "refused"> {
  const socket = new WebSocket(`${apiBase.replace("http", "ws")}/events`)
  return new Promise((resolve) => {
    socket.onopen = () => resolve("opened")
    socket.onclose = () => resolve("refused")
  })
}

describe("a test without stubs", () => {
  it("is refused by the development backend's address, by request and live connection", async () => {
    // The test page is on localhost, where the app talks to the development backend
    const developmentBase = browserClientPlatform.apiBase()
    await expect(fetch(`${developmentBase}/projects`)).rejects.toThrow(TypeError)
    await expect(connectLive(developmentBase)).resolves.toBe("refused")
  })

  it("opens no connection to a backend that is listening", async () => {
    await expect(fetch(`${listeningBase}/projects`)).rejects.toThrow(TypeError)
    await expect(connectLive(listeningBase)).resolves.toBe("refused")
    expect(connectionCount).toBe(0)
  })
})
