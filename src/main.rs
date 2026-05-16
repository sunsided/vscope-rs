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

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    event_loop.run_app(&mut app::App::default()).unwrap();
}
