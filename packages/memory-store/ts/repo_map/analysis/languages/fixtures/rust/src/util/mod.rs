pub mod shape;

pub use self::shape::Shape;

pub fn clamp(value: u32) -> u32 {
    value.min(10)
}
