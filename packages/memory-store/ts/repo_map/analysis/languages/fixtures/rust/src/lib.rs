pub mod app;
mod broken;
mod store;
mod util;

pub use store::Item;
pub use crate::util::{clamp as limit, Shape};

/// Clamps twice.
pub fn twice(value: u32) -> u32 {
    util::clamp(util::clamp(value))
}
