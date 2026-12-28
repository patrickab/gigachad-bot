// The tabs of the store window, in the order shown.
import type { StoreTab } from "./defineStoreTab"
import { AGENTS_TAB, CONNECTORS_TAB, SKILLS_TAB } from "./libraryTabs"
import { PI_PACKAGES_TAB } from "./piPackages"

export const STORE_TABS: readonly StoreTab[] = [AGENTS_TAB, SKILLS_TAB, CONNECTORS_TAB, PI_PACKAGES_TAB]
