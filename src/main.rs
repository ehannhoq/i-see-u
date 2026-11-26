pub mod model;
pub mod dataset;
pub mod batcher;
pub mod constants;
pub mod train;
pub mod inference;

use std::env;
use burn::tensor::{Device, FloatDType, IntDType};

fn train() {
    let mut device = Device::cuda(0);
    device.configure((FloatDType::BF16, IntDType::I32)).unwrap();
    device = device.autodiff().gradient_checkpointing();

    train::train(device, 150, 32, 1e-3, "model/");
}

fn inference(weights_path: Option<&str>) {
    let mut device = Device::cuda(0);
    device.configure((FloatDType::BF16, IntDType::I32)).unwrap();
    let _ = inference::inference(&device, weights_path);
}

fn main() {
    let args: Vec<String> = env::args().collect();

    match args.get(1).map(String::as_str) {
        Some("train") => train(),
        Some("inference") => inference(args.get(2).map(String::as_str)),
        _ => eprintln!("Usage: <program> [train|inference]"),
    }
}