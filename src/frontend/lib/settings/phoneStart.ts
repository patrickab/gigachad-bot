// A phone's choice of the phone UI: what counts as a phone, where the choice is stored, and the inline head script
// that then opens the phone UI at the app's bare address. An address with a query or fragment stays as it is.

export const PHONE_QUERY = "(max-width: 767px) and (pointer: coarse)"
export const PHONE_UI_CHOICE_KEY = "phone-ui-chosen"

// The source of this function runs inline in the page: it may use only its parameters and browser globals
function openChosenPhoneUi(key: string, phoneQuery: string, basePath: string, phoneStart: string) {
  const isBareAddress = location.pathname.replace(/\/$/, "") === basePath && !location.search && !location.hash
  if (isBareAddress && localStorage.getItem(key) === "true" && matchMedia(phoneQuery).matches) location.replace(phoneStart)
}

/** The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it. */
export function phoneStartScript(basePath: string, phoneStart: string): string {
  const parameters = [PHONE_UI_CHOICE_KEY, PHONE_QUERY, basePath, phoneStart].map((value) => JSON.stringify(value))
  return `(${openChosenPhoneUi})(${parameters.join(", ")})`
}
