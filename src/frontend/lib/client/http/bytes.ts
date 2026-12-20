// Byte reads of URLs the backend handed out (raw files, PDFs, images, attachments, canvas export images).
// - Its own module, not part of `api/`: a test faking the HTTP API keeps real byte reads over its stubbed `fetch`
// - Goes through the layer's HTTP client, so it gets the device header, the offline retry and the pool switch
import { dataOf, sendUntyped } from "./request"
import type { ApiInit } from "./request"

/**
 * The bytes behind `url`; rejects with `ApiError` on a non-2xx.
 *
 * `url` is absolute as given (asset and media URLs, also `blob:` and `data:`), never prefixed with the API base; a
 * root-relative backend path (`/api/assets/...`) resolves against the backend's root.
 */
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob> {
  return dataOf(sendUntyped<Blob>(url, init, "blob"))
}
