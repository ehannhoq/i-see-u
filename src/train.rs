use std::{path::Path, sync::{Arc, atomic::{AtomicBool, Ordering}}, time::Instant};

use burn::{Tensor, data::{dataloader::DataLoaderBuilder, dataset::{Dataset, transform::PartialDataset}}, lr_scheduler::{cosine::CosineAnnealingLrSchedulerConfig, linear::LinearLrSchedulerConfig}, module::Module, optim::{AdamWConfig, GradientsParams}, tensor::{Device, activation::sigmoid}};
use indicatif::{MultiProgress, ProgressBar};

use crate::{batcher::{LandmarkBatch, LandmarkBatcher}, constants::{NUM_LANDMARKS, SX, SY}, dataset::LandmarkDataset, model::Model};

pub struct TrainingConfig {
    pub device: Device,
    pub max_epochs: usize,
    pub warmup_epochs: usize,
    pub patience_epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub save_path: String,
}

pub fn loss_fn(output: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    let [batch, _, _, _] = output.dims();

    let output = output.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);
    let target = target.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);

    let output_offsets = output.clone().narrow(4, 0, 2);
    let target_offsets = target.clone().narrow(4, 0, 2);
    let output_conf = sigmoid(output.narrow(4, 2, 1));
    let target_conf = target.narrow(4, 2, 1);

    let num_positive = target_conf.clone().sum().clamp_min(1.0);

    let offset_loss = (output_offsets - target_offsets)
        .powf_scalar(2.0)
        .mul(target_conf.clone())
        .sum()
        / num_positive.clone();
    
    let conf_weight = target_conf.clone().mul_scalar(9.0).add_scalar(0.01);
    let conf_loss = (output_conf - target_conf)
        .powf_scalar(2.0)
        .mul(conf_weight)
        .sum()
        / num_positive;

    offset_loss + conf_loss
}

pub fn train(config: TrainingConfig) {
    let total = LandmarkDataset::new().len();
    let split = total * 9 / 10;

    let train_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(config.batch_size)
        .shuffle(1)
        .num_workers(4)
        .set_device(config.device.clone())
        .build(PartialDataset::new(LandmarkDataset::new(), 0, split));

    let validation_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(config.batch_size)
        .num_workers(4)
        .set_device(config.device.clone())
        .build(PartialDataset::new(LandmarkDataset::new(), split, total));

    
    let mut model = Model::new(&config.device);
    let mut optim = AdamWConfig::new().init();

    const WARMUP_EPOCHS: usize = 10;
    let mut warmup_scheduler = LinearLrSchedulerConfig::new(config.learning_rate * 0.1, config.learning_rate, WARMUP_EPOCHS).init().expect("Invalid learning rate for warmup scheduler config.");
    let mut scheduler = CosineAnnealingLrSchedulerConfig::new(config.learning_rate, config.max_epochs - WARMUP_EPOCHS).init().expect("Invalid learning rate for scheduler config.");

    let mut best_loss = f32::MAX;

    let mut epochs_without_improvement = 0;

    let progress_bars = MultiProgress::new();
    let epoch_prog = progress_bars.add(ProgressBar::new(config.max_epochs as u64));

    let batch_prog = progress_bars.add(ProgressBar::new(0));

    let start_time = Instant::now();

    let interrupted = Arc::new(AtomicBool::new(false));
    ctrlc::set_handler({
        let interrupted = interrupted.clone();
        move || interrupted.store(true, Ordering::SeqCst)
    }).expect("Failed to set Ctrl+C handler.");

    for epoch in 1..=config.max_epochs {
        let mut train_loss = 0.0f32;
        let mut train_batches = 0;

        let lr = if epoch < WARMUP_EPOCHS { warmup_scheduler.step() } else { scheduler.step() };

        batch_prog.reset();
        batch_prog.set_length(split.div_ceil(config.batch_size) as u64);

        epoch_prog.inc(1);

        for batch in train_loader.iter().map(Result::unwrap) {
            if interrupted.load(Ordering::SeqCst) {
                break;
            }

            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model.forward(features), targets);
            train_loss += loss.clone().into_scalar::<f32>();
            train_batches += 1;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(lr.clone(), model, grads);
            
            batch_prog.inc(1);
        }

        if interrupted.load(Ordering::SeqCst) {
            progress_bars.println(format!("Interrupted at epoch {epoch}. Saving final model.")).expect("Failed to print interrupt message.");
            break;
        }

        let model_valid = model.valid();
        let mut valid_loss = 0.0f32;
        let mut valid_batches = 0;

        batch_prog.reset();
        batch_prog.set_length((total - split).div_ceil(config.batch_size) as u64);

        for batch in validation_loader.iter().map(Result::unwrap) {
            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model_valid.forward(features), targets);
            valid_loss += loss.clone().into_scalar::<f32>();
            valid_batches += 1;

            batch_prog.inc(1);
        }

        train_loss /= train_batches as f32;
        valid_loss /= valid_batches as f32;

        if valid_loss < best_loss {
            best_loss = valid_loss;
            epochs_without_improvement = 0;
            
            progress_bars.println(format!("New best improvement: {} at epoch {}. Saving model.", best_loss, epoch)).expect("Failed to print best model message.");
            model.clone().save_file(Path::new(&config.save_path).join(format!("best"))).expect("Failed to save best model.");
        } else {
            epochs_without_improvement += 1;
        }

        if epochs_without_improvement > config.patience_epochs {
            progress_bars.println(format!("Early stopping at {}: Model failed to improve in {}.", epoch, epochs_without_improvement)).expect("Failed to print early stopping message.");
            break;
        }

        progress_bars.println(format!("Epoch {epoch}/{} | train loss: {:.5} | validation loss: {:.5}", config.max_epochs, train_loss, valid_loss)).expect("Failed to print epoch summary.");
    }

    model.save_file(Path::new(&config.save_path).join(format!("final"))).expect("Failed to save final model.");

    batch_prog.finish_and_clear();
    epoch_prog.finish_and_clear();

    let elapsed_time = start_time.elapsed();
    println!("Training time: {} seconds.", elapsed_time.as_secs());
}