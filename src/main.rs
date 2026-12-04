pub mod model;
pub mod dataset;
pub mod batcher;
pub mod constants;
pub mod train;
pub mod inference;

use std::env;
use burn::tensor::{Device, FloatDType, IntDType};

use crate::train::TrainingConfig;

fn train() {
    let mut device = Device::cuda(0);
    device.configure((FloatDType::BF16, IntDType::I32)).unwrap();
    device = device.autodiff().gradient_checkpointing();
    
    let config = TrainingConfig { device: device, max_epochs: 80, warmup_epochs: 8, patience_epochs: 7, min_delta: 0.001, batch_size: 16, learning_rate: 1e-3, save_path: "model/".to_string() };
    train::train(config);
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