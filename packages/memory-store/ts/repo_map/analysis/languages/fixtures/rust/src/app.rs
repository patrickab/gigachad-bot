mod handler;

use crate::store::{self, Item, Kind as ItemKind};
use super::util::{shape::Shape, clamp};
use self::handler::handle;
use serde::Deserialize;

pub fn run(kind: ItemKind) -> Item {
    let item = Item { name: String::new() };
    handle(&item);
    handler::reply();
    handler::reply();
    clamp(store::count());
    item
}

fn shadowed(clamp: u32) -> u32 {
    clamp
}

pub fn twice(item: &Item) {
    handle(item);
    let callback = |item: &Item| handle(item);
    callback(item);
}

fn hidden(handles: Vec<(u32, u32)>, maybe: Option<u32>) -> u32 {
    let first = |handle: u32| handle + 1;
    let second = |handle| handle;
    if let Some(handle) = maybe {
        return handle;
    }
    for (index, handle) in handles {
        return handle + index;
    }
    match maybe {
        Some(ref handle) => *handle,
        None => {
            let handle = 3;
            handle
        }
    }
}

fn hidden_by_parameter((handle, other): (u32, u32)) -> u32 {
    handle + other
}
