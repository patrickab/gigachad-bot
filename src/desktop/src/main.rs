//! The desktop program's entry point; Android never runs it.

// No console window beside the app on Windows
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    gigachad_bot_app::run();
}
