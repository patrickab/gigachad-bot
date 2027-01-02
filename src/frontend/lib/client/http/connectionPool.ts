// Which of the browser's connections requests go over, so that one that hangs on a dead connection is sent again over another.
// Stays free of imports: the shared cache of backend values uses it without loading the HTTP client.

// Tailscale Serve can drop an HTTP/2 connection without a reset, and the browser reuses it until TCP gives up. Chrome keeps
// credentialed and uncredentialed requests on separate connections, so switching between them takes a fresh one.
let connectionPool = 0

export function currentConnectionPool(): number {
  return connectionPool
}

/** Whether requests over `pool` carry credentials. */
export function isCredentialedPool(pool: number): boolean {
  return pool % 2 === 1
}

/** Send later requests over a fresh connection. Does nothing when `pool` was left already. */
export function leaveConnectionPool(pool: number): void {
  if (pool === connectionPool) connectionPool += 1
}
