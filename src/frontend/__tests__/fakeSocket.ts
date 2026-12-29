// The one fake WebSocket of the frontend tests: it records what the client sends, and the test plays the server's part.
// A file with a special backend end extends `FakeSocket`.
import { vi } from "vitest"

export class FakeSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSING = 2
  static readonly CLOSED = 3
  static instances: FakeSocket[] = []

  readyState: number = FakeSocket.CONNECTING
  isClosedByClient = false
  readonly sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: ((event: { code: number; reason: string }) => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.instances.push(this)
  }

  get frames(): unknown[] {
    return this.sent.map((frame) => JSON.parse(frame))
  }

  send(data: string): void {
    if (this.readyState !== FakeSocket.OPEN) throw new Error("send on a socket that is not open")
    this.sent.push(data)
  }

  close(): void {
    if (this.readyState === FakeSocket.CLOSED) return
    this.isClosedByClient = true
    this.drop(1000)
  }

  /** The server accepts. */
  open(): void {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  /** The connection breaks or the server closes. */
  drop(code = 1006, reason = ""): void {
    this.readyState = FakeSocket.CLOSED
    this.onclose?.({ code, reason })
  }

  receive(message: unknown): void {
    this.receiveRaw(JSON.stringify(message))
  }

  receiveRaw(data: unknown): void {
    this.onmessage?.({ data })
  }
}

/** Empties `instances` and puts `FakeSocket` in place of `WebSocket`. */
export function stubFakeSocket(): void {
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", FakeSocket)
}

/** The socket opened last. */
export function latestSocket(): FakeSocket {
  const socket = FakeSocket.instances.at(-1)
  if (!socket) throw new Error("no socket has been opened")
  return socket
}
