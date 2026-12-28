// The id of this installation, by which the change feed tells a device's own writes from those of others.
import { clientPlatform } from "../setup"

const DEVICE_ID_STORAGE_KEY = "gigachad-device-id"

/** Undefined when storage keeps nothing (server render, blocked storage). */
export function getDeviceId(): string | undefined {
  const { storage } = clientPlatform()
  const existing = storage.get(DEVICE_ID_STORAGE_KEY)
  if (existing) return existing
  storage.set(DEVICE_ID_STORAGE_KEY, crypto.randomUUID())
  return storage.get(DEVICE_ID_STORAGE_KEY) ?? undefined
}

export function deviceHeaders(): Record<string, string> {
  const deviceId = getDeviceId()
  return deviceId ? { "X-Device-Id": deviceId } : {}
}
