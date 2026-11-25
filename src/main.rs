pub mod model;
pub mod dataset;
pub mod batcher;
pub mod constants;
pub mod train;

use burn::tensor::Device;

fn main() {
    let device = Device::wgpu(Default::default());
    train::train(device, 100, 4, 1e-3, "model");
}