// The per-install device id, kept in the platform's storage and sent as `X-Device-Id` on every request.
import { clientPlatform } from "../setup"

const DEVICE_ID_STORAGE_KEY = "gigachad-device-id"

/** Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps nothing (server render, blocked storage). */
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
