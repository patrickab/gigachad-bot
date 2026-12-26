//! The desktop program: starts the app of `lib.rs`. Android loads that library directly and never runs this file.

// No console window beside the app on Windows
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    gigachad_bot_app::run();
}
