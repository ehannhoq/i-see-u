use burn::{
data::dataloader::batcher::Batcher, prelude::*,
};

use crate::{constants::{MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, NUM_LANDMARKS, SX, SY}, dataset::DatasetItem, model::encode};

#[derive(Clone, Default)]
pub struct LandmarkBatcher { }

#[derive(Clone, Debug)]
pub struct LandmarkBatch {
    pub features: Tensor<4>,
    pub targets: Tensor<4>,
}

impl Batcher<DatasetItem, LandmarkBatch> for LandmarkBatcher {
    fn batch(&self, items: Vec<DatasetItem>, device: &Device) -> LandmarkBatch {
        let batch_size = items.len();

        let features = Tensor::<4>::from_data(
            TensorData::new(
                items.iter().flat_map(|item| item.features.iter().copied()).collect::<Vec<f32>>(),
                [batch_size, 3, MODEL_INPUT_HEIGHT as usize, MODEL_INPUT_WIDTH as usize]
            ),
            device
        );

        let landmarks = Tensor::<3>::from_data(
            TensorData::new(
                items.iter().flat_map(|item| item.landmarks.iter().copied()).collect::<Vec<f32>>(),
                [batch_size, NUM_LANDMARKS, 2],
            ),
            device,
        );

        let targets = encode(landmarks, device);

        LandmarkBatch { features, targets }
    }
}