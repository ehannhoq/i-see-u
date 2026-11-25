use burn::{Tensor, data::{dataloader::DataLoaderBuilder, dataset::{Dataset, transform::PartialDataset}}, module::Module, optim::{AdamConfig, GradientsParams}, tensor::{Device, activation::sigmoid}};

use crate::{batcher::{LandmarkBatch, LandmarkBatcher}, constants::{NUM_LANDMARKS, SX, SY}, dataset::LandmarkDataset, model::Model};

pub fn loss_fn(output: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    let [batch, _, _, _] = output.dims();

    let output = output.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);
    let target = target.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);

    let output_offsets = output.clone().narrow(4, 0, 2);
    let target_offsets = output.clone().narrow(4, 0, 2);
    let output_conf = sigmoid(output.narrow(4, 2, 1));
    let target_conf = target.narrow(4, 2, 1);

    let num_positive = target_conf.clone().sum().clamp_min(1.0);

    let offset_loss = (output_offsets - target_offsets)
        .powf_scalar(2.0)
        .mul(target_conf.clone())
        .sum()
        / num_positive.clone();
    
    let conf_weight = target_conf.clone().mul_scalar(9.0).add_scalar(1.0);
    let conf_loss = (output_conf - target_conf)
        .powf_scalar(2.0)
        .mul(conf_weight)
        .sum()
        / num_positive;

    offset_loss + conf_loss
}

pub fn train(
    device: Device,
    num_epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    model_path: &str,
) {
    let device_train = device.autodiff();

    let total = LandmarkDataset::new().len();
    let split = total * 9 / 10;

    let train_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(batch_size)
        .shuffle(1)
        .num_workers(4)
        .set_device(device_train.clone())
        .build(PartialDataset::new(LandmarkDataset::new(), 0, split));

    let validation_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(batch_size)
        .num_workers(4)
        .set_device(device_train.clone())
        .build(PartialDataset::new(LandmarkDataset::new(), split, total));

    let mut model = Model::new(&device_train);
    let mut optim = AdamConfig::new().init();

    for epoch in 1..=num_epochs {
        let mut train_loss = 0.0f32;
        let mut train_batches = 0;

        for batch in train_loader.iter().map(Result::unwrap) {
            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model.forward(features), targets);
            train_loss += loss.clone().into_scalar::<f32>();
            train_batches += 1;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(learning_rate, model, grads);
        }

        let model_valid = model.valid();
        let mut valid_loss = 0.0f32;
        let mut valid_batches = 0;

        for batch in validation_loader.iter().map(Result::unwrap) {
            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model_valid.forward(features), targets);
            valid_loss += loss.clone().into_scalar::<f32>();
            valid_batches += 1;
        }

        println!(
            "Epoch {epoch}/{num_epochs} | train loss: {:.5} | validation loss: {:.5}",
            train_loss / train_batches as f32,
            valid_loss / valid_batches as f32
        );
    }

    model
        .save_file(model_path)
        .expect("Failed to save model.")
}