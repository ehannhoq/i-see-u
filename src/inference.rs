use std::time::Duration;

use burn::{Tensor, module::Module, tensor::{Device, FloatDType, TensorData}};
use image::imageops::FilterType;
use minifb::{Window, WindowOptions};

use crate::{constants::{MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH}, model::{Model, decode}};

pub fn inference(device: &Device, weights_path: Option<&str>) -> Result<(), cameras::Error> {
    let weight_path = if weights_path.is_some() { weights_path.unwrap() } else { "best" }; 

    let mut model = Model::new(&device)
        .valid()
        .try_load_file(format!("model/{weight_path}.bpk"))
        .expect("Failed to load model");

    let camera_devices = cameras::devices()?;
    let camera_device = camera_devices.first().expect("No cameras available");

    let config = cameras::StreamConfig {
        resolution: cameras::Resolution { width: 1920, height: 1080 },
        framerate: 30,
        pixel_format: cameras::PixelFormat::Bgra8
    };

    let camera = cameras::open(camera_device, config)?;

    let mut window = Window::new("Face Landmarks", 1920, 1080, WindowOptions::default()).expect("Failed to create webcam window");
    let mut buffer = vec![0u32; 1920 * 1080];

    while window.is_open() {
        let frame = cameras::next_frame(&camera, Duration::from_secs(2))?;
        let rgb = cameras::to_rgb8(&frame)?;

        for (pixel, chunk) in buffer.iter_mut().zip(rgb.chunks_exact(3)) {
            *pixel = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | chunk[2] as u32;
        }

        let resized = image::imageops::resize(
            &image::RgbImage::from_raw(1920, 1080, rgb.to_vec()).expect("Frame size mismatch"),
            MODEL_INPUT_WIDTH as u32,
            MODEL_INPUT_HEIGHT as u32,
            FilterType::Triangle
        );

        let mut features = vec![0.0f32; 3 * MODEL_INPUT_WIDTH as usize * MODEL_INPUT_HEIGHT as usize];
        for (i, pixel) in resized.pixels().enumerate() {
            for channel in 0..3 {
                features[channel * MODEL_INPUT_WIDTH as usize * MODEL_INPUT_HEIGHT as usize + i]
                    = pixel[channel] as f32 / 255.0;
            }
        }

        let output = model
            .forward(Tensor::<4>::from_data(
                TensorData::new(features, [1, 3, MODEL_INPUT_HEIGHT as usize, MODEL_INPUT_WIDTH as usize]),
                device
            ))
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .expect("Failed to read model output");

            
        for [x, y] in decode(&output).into_iter().flatten() {
            let (px, py) = ((x * 1920.0) as i32, (y * 1080.0) as i32);

            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (wx, wy) = (px + dx, py + dy);

                    if (0..1920).contains(&wx) && (0..1080).contains(&wy) {
                        buffer[wy as usize * 1920 + wx as usize] = 0x00FF00;
                    }
                }
            }
        }

        window
            .update_with_buffer(&buffer, 1920, 1080)
            .expect("Failed to update window");
    }

    Ok(())
}