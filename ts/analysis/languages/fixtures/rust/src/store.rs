use std::collections::HashMap;

/// An item of the store.
/// It has a name.
#[derive(Debug, Clone)]
pub struct Item {
    pub name: String,
}

pub struct Id(pub u64);

/// The kinds of items.
pub enum Kind {
    Small,
    Large,
}

pub trait Named {
    fn name(&self) -> &str;
}

pub type Items = HashMap<u32, Item>;

pub const LIMIT: u32 = 10;
static COUNTER: u32 = 0;

pub(crate) fn count() -> u32 {
    LIMIT + COUNTER
}

// A plain comment is no documentation.
fn helper(item: &Item) -> String {
    item.name.clone()
}

#[macro_export]
macro_rules! item {
    ($name:expr) => {
        Item { name: $name }
    };
}
