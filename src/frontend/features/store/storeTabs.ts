// The tabs of the store window, in the order shown: a new kind of thing to install is one entry here.
// Loads with the window through `LazyStoreWindow`, never statically from the start page.
import type { StoreTab } from "./defineStoreTab"
import { PI_PACKAGES_TAB } from "./piPackages"

export const STORE_TABS: readonly StoreTab[] = [PI_PACKAGES_TAB]
