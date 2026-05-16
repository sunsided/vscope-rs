//! winit application handler: window lifecycle and input dispatch.

use std::collections::HashSet;
use std::sync::Arc;

use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::renderer::{BUILD, State};

/// Top-level application state implementing winit's `ApplicationHandler` trait.
///
/// Holds the optional GPU `State` (created on first resume) and the set of
/// currently-held keyboard keys. Both live here so the renderer and input
/// logic share the key set without locking.
#[derive(Default)]
pub struct App {
    /// GPU render state. `None` before the first `resumed` event.
    pub state: Option<State>,
    /// Set of physical key codes currently pressed. Updated in `window_event`.
    pub keys: HashSet<KeyCode>,
}

impl ApplicationHandler for App {
    /// Called by winit when the application window is (re-)created.
    ///
    /// Creates the OS window at 800x600 logical pixels with the title
    /// `"vscope-rs (build N)"`, attempts to lock the cursor (falls back to
    /// Confined if Locked is unsupported), hides the cursor, then initialises
    /// the wgpu `State` synchronously via `pollster::block_on`.
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(format!("vscope-rs (build {BUILD})"))
                        .with_inner_size(winit::dpi::LogicalSize::new(800u32, 600u32)),
                )
                .unwrap(),
        );
        let _ = window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        window.set_cursor_visible(false);
        self.state = Some(pollster::block_on(State::new(window)));
    }

    /// Dispatch a window event to the renderer and input system.
    ///
    /// Handled events:
    /// - `CloseRequested`: exit the event loop.
    /// - `Focused(false)`: release cursor grab and make cursor visible.
    /// - `Focused(true)`: re-acquire cursor grab (Locked preferred, Confined fallback).
    /// - `Resized`: forward to `State::resize` so the swap chain and depth texture rebuild.
    /// - `KeyboardInput`: Escape exits; Digit1 toggles the sky; all physical keys update `self.keys`.
    /// - `RedrawRequested`: call `State::render`, then immediately request the next frame.
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                let _ = state.window.set_cursor_grab(CursorGrabMode::None);
                state.window.set_cursor_visible(true);
            }
            WindowEvent::Focused(true) => {
                let _ = state
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| state.window.set_cursor_grab(CursorGrabMode::Confined));
                state.window.set_cursor_visible(false);
            }
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::KeyboardInput {
                event: key_event, ..
            } => {
                if let PhysicalKey::Code(code) = key_event.physical_key {
                    if key_event.state == winit::event::ElementState::Pressed {
                        match code {
                            KeyCode::Escape => {
                                event_loop.exit();
                                return;
                            }
                            KeyCode::Digit1 => {
                                state.toggle_sky();
                            }
                            _ => {}
                        }
                    }
                    match key_event.state {
                        winit::event::ElementState::Pressed => {
                            self.keys.insert(code);
                        }
                        winit::event::ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                state.render(&self.keys);
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    /// Translate raw mouse motion into camera yaw and pitch deltas.
    ///
    /// Sensitivity: 0.002 rad/pixel (about 785 pixels of horizontal movement
    /// rotates the view 90°). Pitch is clamped to ±89.1° (`FRAC_PI_2 * 0.99`)
    /// after accumulation to prevent the camera from flipping at the poles.
    /// Only `DeviceEvent::MouseMotion` is handled; all other device events are ignored.
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        // Mouse sensitivity in radians per pixel.
        const SENSITIVITY: f32 = 0.002;
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let Some(state) = &mut self.state else { return };
            state.camera.yaw -= dx as f32 * SENSITIVITY;
            state.camera.pitch -= dy as f32 * SENSITIVITY;
            state.camera.pitch = state.camera.pitch.clamp(
                -std::f32::consts::FRAC_PI_2 * 0.99,
                std::f32::consts::FRAC_PI_2 * 0.99,
            );
        }
    }
}
