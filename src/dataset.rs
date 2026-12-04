use std::{path::PathBuf, fs};

use burn::data::dataset::{Dataset, DatasetError};
use image::imageops::FilterType;
use rand::RngExt;
use rayon::prelude::*;

use crate::{constants::{MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, NUM_LANDMARKS} };

#[derive(Clone, Debug)]
pub struct DatasetItem {
    pub features: Vec<f32>,
    pub landmarks: Vec<f32>
}

pub struct LandmarkDataset {
    paths: Vec<PathBuf>,
    landmarks: Vec<[[f32; 2]; NUM_LANDMARKS]>,
}

impl LandmarkDataset {
    pub fn new() -> Self {
        let (paths, landmarks): (Vec<PathBuf>, Vec<[[f32; 2]; NUM_LANDMARKS]>) = (0..fs::read_dir("data")
            .expect("Couldn't read data dir")
            .filter(|entry| {
                entry.as_ref().is_ok_and(|entry| entry.file_name().to_string_lossy().ends_with("_ldmks.txt"))
            })
            .count())
            .into_par_iter()
            .map(|i| {
                let png_path = PathBuf::from(format!("data/{i:06}.png"));

                let txt_path = PathBuf::from(format!("data/{i:06}_ldmks.txt"));
                let text_file = fs::read_to_string(&txt_path)
                    .unwrap_or_else(|err| panic!("Failed to open {}: {err}", txt_path.display()));

                let lines: Vec<[f32; 2]> = text_file
                    .lines()
                    .map(|line| {
                        let coords: Vec<f32> = line.split_whitespace().map(|str| str.parse().unwrap()).collect();
                        coords.try_into().expect("Landmark must be two coordinates")
                    })
                    .collect();

                let landmarks_count = lines.len();

                // `unwrap_or_else` builds the error message only on failure. The original
                // `expect(&format!(..))` allocated that string on every iteration.
                let points: [[f32; 2]; NUM_LANDMARKS] = lines
                    .try_into()
                    .unwrap_or_else(|_| panic!("File must contain {NUM_LANDMARKS} landmarks, has {landmarks_count}"));

                (png_path, points)
            })
            .unzip();

        Self {
            paths,
            landmarks
        }
    }
}

impl Dataset<DatasetItem> for LandmarkDataset {
    fn get(&self, index: usize) -> std::result::Result<DatasetItem, DatasetError> {
        let mut rng = rand::rng();

        let scale: f32 = rng.random_range(0.6..=1.3);
        let size = (MODEL_INPUT_HEIGHT as f32 * scale) as u32;

        let offset_x = rng.random_range((MODEL_INPUT_WIDTH - size as i32).min(0)..=(MODEL_INPUT_WIDTH - size as i32).max(0));
        let offset_y = rng.random_range((MODEL_INPUT_HEIGHT - size as i32).min(0)..=(MODEL_INPUT_HEIGHT - size as i32).max(0));

        let rgb = image::open(self.paths.get(index).expect("No path found."))
                                        .expect("Could not open image.")
                                        .resize_exact(size, size, FilterType::Triangle)
                                        .to_rgb8();

        let mut features = vec![0.0f32; 3 * MODEL_INPUT_WIDTH as usize * MODEL_INPUT_HEIGHT as usize];
        for y in 0..MODEL_INPUT_HEIGHT as u32 {
            for x in 0..MODEL_INPUT_WIDTH as u32 {
                let pixel = rgb.get_pixel(
                    (x as i32 - offset_x).clamp(0, size as i32 - 1) as u32,
                    (y as i32 - offset_y).clamp(0, size as i32 - 1) as u32
                );
                for channel in 0..3 {
                    features[channel * MODEL_INPUT_WIDTH as usize * MODEL_INPUT_HEIGHT as usize
                                    + y as usize * MODEL_INPUT_WIDTH as usize + x as usize]
                            = pixel[channel] as f32 / 255.0;
                }
            }
        }

        let mut landmarks = *self.landmarks.get(index).expect("Could not find specified landmark.");
        for landmark in landmarks.iter_mut() {
            landmark[0] = (landmark[0] / 512.0 * size as f32 + offset_x as f32) / MODEL_INPUT_WIDTH as f32;
            landmark[1] = (landmark[1] / 512.0 * size as f32 + offset_y as f32) / MODEL_INPUT_HEIGHT as f32;
        }

        Ok(DatasetItem { features, landmarks: landmarks.into_iter().flatten().collect() })
    }

    fn len(&self) -> usize {
        self.paths.len()
    }
}