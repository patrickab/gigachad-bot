// The id by which the change feed tells a page's own writes from those of others. Every loaded page counts as a device of
// its own, so that the tabs and windows of one browser hear of each other's changes.

const deviceId = crypto.randomUUID()

export function getDeviceId(): string {
  return deviceId
}

export function deviceHeaders(): Record<string, string> {
  return { "X-Device-Id": deviceId }
}
