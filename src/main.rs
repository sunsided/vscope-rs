//! Binary entry point for vscope-rs.
//!
//! Initialises `env_logger` for wgpu debug output, creates a `winit`
//! event loop, and runs [`app::App`].
//! All window/GPU lifecycle is managed by `App` via the
//! `winit::application::ApplicationHandler` trait.

mod app;
mod camera;
mod fire;
mod math;
mod particles;
mod perlin;
mod renderer;
mod scene;
mod shaders;
mod water;

use winit::event_loop::EventLoop;

/// Initialise logging, create the event loop, and run the application to completion.
///
/// `env_logger` reads the `RUST_LOG` environment variable (e.g. `RUST_LOG=wgpu=warn`).
/// The event loop blocks until the user closes the window or presses Escape.
///
/// # Panics
///
/// Panics if `winit` cannot create an event loop, or if running the application
/// returns an error (both are platform-specific failures).
fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    event_loop.run_app(&mut app::App::default()).unwrap();
}
