use std::{path::Path, sync::{Arc, atomic::{AtomicBool, Ordering}}, time::Instant};

use burn::{Tensor, data::{dataloader::DataLoaderBuilder, dataset::{Dataset, transform::PartialDataset}}, lr_scheduler::{cosine::CosineAnnealingLrSchedulerConfig, linear::LinearLrSchedulerConfig}, module::Module, optim::{AdamWConfig, GradientsParams}, tensor::{Device, TensorData, activation::sigmoid}};
use indicatif::{MultiProgress, ProgressBar};

use crate::{batcher::{LandmarkBatch, LandmarkBatcher}, constants::{NUM_LANDMARKS, SX, SY}, dataset::LandmarkDataset, model::Model};

pub struct TrainingConfig {
    pub device: Device,
    pub max_epochs: usize,
    pub warmup_epochs: usize,
    pub patience_epochs: usize,
    pub min_delta: f32,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub save_path: String,
}

pub fn loss_fn(output: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    let [batch, _, _, _] = output.dims();

    let output = output.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);
    let target = target.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);

    let pupil_weight = Tensor::<5>::from_floats(
        TensorData::new(
            (0..NUM_LANDMARKS)
                .map(|i| if i >= NUM_LANDMARKS - 2 { 5.0f32 } else { 1.0f32 })
                .collect::<Vec<f32>>(),
                [1, 1, 1, NUM_LANDMARKS, 1]
        ),
        &output.device(),
    );

    let output_offsets = output.clone().narrow(4, 0, 2);
    let target_offsets = target.clone().narrow(4, 0, 2);
    let output_conf = sigmoid(output.narrow(4, 2, 1));
    let target_conf = target.narrow(4, 2, 1);

    let num_positive = target_conf.clone().sum().clamp_min(1.0);

    let offset_loss = (output_offsets - target_offsets)
        .square()
        .mul(target_conf.clone())
        .mul(pupil_weight.clone())
        .sum()
        / num_positive.clone();
    
    let conf_weight = target_conf.clone().mul_scalar(9.0).add_scalar(0.01);
    let conf_loss = (output_conf - target_conf)
        .square()
        .mul(conf_weight)
        .mul(pupil_weight)
        .sum()
        / num_positive;

    offset_loss + conf_loss
}

pub fn train(config: TrainingConfig) {
    let dataset = Arc::new(LandmarkDataset::new());

    let total = dataset.len();
    let split = total * 9 / 10;

    let train_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(config.batch_size)
        .shuffle(1)
        .num_workers(4)
        .set_device(config.device.clone())
        .build(PartialDataset::new(dataset.clone(), 0, split));

    let validation_loader = DataLoaderBuilder::new(LandmarkBatcher::default())
        .batch_size(config.batch_size)
        .num_workers(2)
        .set_device(config.device.clone())
        .build(PartialDataset::new(dataset, split, total));

    
    let mut model = Model::new(&config.device);
    let mut optim = AdamWConfig::new().init();

    let mut warmup_scheduler = LinearLrSchedulerConfig::new(config.learning_rate * 0.1, config.learning_rate, config.warmup_epochs).init().expect("Invalid learning rate for warmup scheduler config.");
    let mut scheduler = CosineAnnealingLrSchedulerConfig::new(config.learning_rate, config.max_epochs - config.warmup_epochs).with_min_lr(config.learning_rate * 0.1).init().expect("Invalid learning rate for scheduler config.");

    let mut best_loss = f32::MAX;

    let mut epochs_without_improvement = 0;

    let progress_bars = MultiProgress::new();
    let epoch_prog = progress_bars.add(ProgressBar::new(config.max_epochs as u64));

    let batch_prog = progress_bars.add(ProgressBar::new(0));

    let mut start_epoch = 1;
    let mut previously_elapsed_time: u64 = 0;

    if std::fs::exists(Path::new(&config.save_path).join("recent_state")).unwrap() {
        model = model.load_file(Path::new(&config.save_path).join("recent"));
        optim = optim.load(Path::new(&config.save_path).join("recent_optim")).expect("Failed to load recent optimizer state.");

        let state = std::fs::read_to_string(Path::new(&config.save_path).join("recent_state")).expect("Failed to read recent state.");
        let mut fields = state.split_whitespace();

        start_epoch = fields.next().expect("Missing epoch in 'recent state'").parse::<usize>().expect("Invalid epoch in 'recent state'");
        best_loss = fields.next().expect("Missing best loss in 'recent state'").parse::<f32>().expect("Invalid best loss in 'recent state'");
        previously_elapsed_time = fields.next().expect("Missing previously elapsed time in 'recent state'").parse::<u64>().expect("Invalid previously elapsed time in 'recent state'");

        for epoch in 1..start_epoch {
            let _ = if epoch < config.warmup_epochs { warmup_scheduler.step() } else { scheduler.step() };
        }

        epoch_prog.set_position((start_epoch - 1) as u64);
    }

    let start_time = Instant::now();

    let interrupted = Arc::new(AtomicBool::new(false));
    ctrlc::set_handler({
        let interrupted = interrupted.clone();
        move || interrupted.store(true, Ordering::SeqCst)
    }).expect("Failed to set Ctrl+C handler.");

    for epoch in start_epoch..=config.max_epochs {
        let lr = if epoch < config.warmup_epochs { warmup_scheduler.step() } else { scheduler.step() };
        
        batch_prog.reset();
        batch_prog.set_length(split.div_ceil(config.batch_size) as u64);
        
        epoch_prog.inc(1);

        let mut train_loss = 0.0f32;
        
        for batch in train_loader.iter().map(Result::unwrap) {
            if interrupted.load(Ordering::SeqCst) {
                break;
            }

            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model.forward(features), targets);
            train_loss += loss.clone().detach().into_scalar::<f32>();

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(lr.clone(), model, grads);
            
            batch_prog.inc(1);
        }

        if interrupted.load(Ordering::SeqCst) {
            progress_bars.println(format!("Interrupted at epoch {epoch}. Saving model.")).expect("Failed to print interrupt message.");
            
            let elapsed_time = previously_elapsed_time + start_time.elapsed().as_secs();
            std::fs::write(
                Path::new(&config.save_path).join("recent_state"),
                format!("{epoch} {best_loss} {elapsed_time}"),
            ).expect("Failed to save recent state.");
            break;
        }

        config.device.memory_cleanup();

        train_loss /= batch_prog.position() as f32;

        let model_valid = model.valid();
        let mut val_loss = 0.0f32;

        batch_prog.reset();
        batch_prog.set_length((total - split).div_ceil(config.batch_size) as u64);

        for batch in validation_loader.iter().map(Result::unwrap) {
            let LandmarkBatch { features, targets} = batch;

            let loss = loss_fn(model_valid.forward(features), targets);
            val_loss += loss.clone().detach().into_scalar::<f32>();

            batch_prog.inc(1);
        }

        val_loss /= batch_prog.position() as f32;

        drop(model_valid);

        if best_loss - val_loss > config.min_delta {
            best_loss = val_loss;
            epochs_without_improvement = 0;
            
            progress_bars.println(format!("New best improvement: {} at epoch {}. Saving model.", best_loss, epoch)).expect("Failed to print best model message.");
            model.clone().save_file(Path::new(&config.save_path).join("best")).expect("Failed to save best model.");
        } else {
            epochs_without_improvement += 1;
        }

        if epochs_without_improvement > config.patience_epochs {
            progress_bars.println(format!("Early stopping at {}: Model failed to improve in {}.", epoch, epochs_without_improvement)).expect("Failed to print early stopping message.");
            break;
        }
        
        config.device.memory_cleanup();

        progress_bars.println(format!("Epoch {epoch}/{} | train loss: {:.5} | validation loss: {:.5}", config.max_epochs, train_loss, val_loss)).expect("Failed to print epoch summary.");
    }

    model.save_file(Path::new(&config.save_path).join("recent")).expect("Failed to save recent model.");

    if interrupted.load(Ordering::SeqCst) {
        optim.save(Path::new(&config.save_path).join("recent_optim")).expect("Failed to save recent optimizer state");
    }
    else {
        let _ = std::fs::remove_file(Path::new(&config.save_path).join("recent_state"));
        let _ = std::fs::remove_file(Path::new(&config.save_path).join("recent_optim.bpk"));
    }

    batch_prog.finish_and_clear();
    epoch_prog.finish_and_clear();

    let elapsed_time = start_time.elapsed().as_secs() + previously_elapsed_time;
    println!("Training time: {} seconds.", elapsed_time);
}