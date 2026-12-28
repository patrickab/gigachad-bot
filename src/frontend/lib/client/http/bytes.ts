// Reads the bytes behind URLs the backend handed out, such as raw files, PDFs, images and attachments.
import { dataOf, sendUntyped } from "./request"
import type { ApiInit } from "./request"

/** The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError` on a non-2xx. */
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob> {
  return dataOf(sendUntyped<Blob>(url, init, "blob"))
}
