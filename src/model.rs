use burn::{
    nn::{
        BatchNorm, BatchNormConfig,
        Relu,
        conv::{Conv2d, Conv2dConfig},
    },
    prelude::*,
    tensor::activation::sigmoid,
};

use crate::constants::SX;
use crate::constants::SY;
use crate::constants::NUM_LANDMARKS;

#[derive(Module, Debug)]
pub struct ResidualBlock {
    conv1: Conv2d,
    batchnorm1: BatchNorm,
    conv2: Conv2d,
    batchnorm2: BatchNorm,
    activation: Relu,
    shortcut: Option<(Conv2d, BatchNorm)>,
}

impl ResidualBlock {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.conv1.forward(input.clone());
        let x = self.batchnorm1.forward(x);
        let x = self.activation.forward(x);
        let x = self.conv2.forward(x);
        let x = self.batchnorm2.forward(x);
        
        let x = x + match &self.shortcut {
            Some((conv, bn)) => bn.forward(conv.forward(input)),
            None => input
        };

        self.activation.forward(x)
    }
}

#[derive(Config, Debug)]
pub struct ResidualBlockConfig {
    in_channels: usize,
    out_channels: usize,
}

impl ResidualBlockConfig {
    pub fn init(&self, device: &Device) -> ResidualBlock {
        let stride = if self.in_channels != self.out_channels {
            2
        } else {
            1
        };

        ResidualBlock {
            conv1: Conv2dConfig::new([self.in_channels, self.out_channels], [3, 3])
                .with_stride([stride, stride])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_initializer(nn::Initializer::KaimingNormal { gain: 2.0_f64.sqrt(), fan_out_only: true })
                .with_bias(false)
                .init(device),
            batchnorm1: BatchNormConfig::new(self.out_channels).init(device),
            conv2: Conv2dConfig::new([self.out_channels, self.out_channels], [3, 3])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_initializer(nn::Initializer::KaimingNormal { gain: 2.0_f64.sqrt(), fan_out_only: true })
                .with_bias(false)
                .init(device),
            batchnorm2: BatchNormConfig::new(self.out_channels).init(device),
            activation: Relu::new(),
            shortcut: if stride == 2 {
                Some((
                    Conv2dConfig::new([self.in_channels, self.out_channels], [1, 1])
                        .with_stride([2, 2])
                        .with_bias(false)
                        .init(device),
                    BatchNormConfig::new(self.out_channels).init(device)
                ))
            } else {
                None
            }
        }
    }
}

#[derive(Module, Debug)]
pub struct Model {
    init_conv: Conv2d,
    init_batchnorm: BatchNorm,
    activation: Relu,
    final_conv: Conv2d,
    blocks: Vec<ResidualBlock>,
}

impl Model {
    pub fn new(device: &Device) -> Self {
        let mut blocks: Vec<ResidualBlock> = Vec::new();

        let transition_block = ResidualBlockConfig::new(64, 64).init(device);
        blocks.push(transition_block);

        for _ in 0..2 {
            let block = ResidualBlockConfig::new(64, 64).init(device);
            blocks.push(block);
        }

        let transition_block = ResidualBlockConfig::new(64, 128).init(device);
        blocks.push(transition_block);

        for _ in 0..3 {
            let block = ResidualBlockConfig::new(128, 128).init(device);
            blocks.push(block);
        }

        let transition_block = ResidualBlockConfig::new(128, 256).init(device);
        blocks.push(transition_block);
        for _ in 0..5 {
            let block = ResidualBlockConfig::new(256, 256).init(device);
            blocks.push(block);
        }

        for _ in 0..3 {
            let block = ResidualBlockConfig::new(256, 256).init(device);
            blocks.push(block);
        }

        Self {
            init_conv: Conv2dConfig::new([3, 64], [7, 7])
                .with_stride([2, 2])
                .with_padding(nn::PaddingConfig2d::Explicit(3, 3, 3, 3))
                .with_initializer(nn::Initializer::KaimingNormal { gain: 2.0_f64.sqrt(), fan_out_only: true })
                .with_bias(false)
                .init(device),
            init_batchnorm: BatchNormConfig::new(64).init(device),
            activation: Relu::new(),
            final_conv: Conv2dConfig::new([256, NUM_LANDMARKS * 3], [1, 1]).init(device),
            blocks,
        }
    }

    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let mut x = input;

        x = self.init_conv.forward(x);
        x = self.init_batchnorm.forward(x);
        x = self.activation.forward(x);

        for block in &self.blocks {
            x = block.forward(x);
        }

        let x = self.final_conv.forward(x).permute([0, 3, 2, 1]);

        let [batch, _, _, _] = x.dims();
        let x = x.reshape([batch, SX, SY, NUM_LANDMARKS, 3]);

        let offsets = x.clone().narrow(4, 0, 2);
        let conf = sigmoid(x.narrow(4, 2, 1));

        Tensor::cat(vec![offsets, conf], 4).reshape([batch, SX, SY, NUM_LANDMARKS * 3])
    }
}

pub fn encode(landmarks: Tensor<3>, device: &Device) -> Tensor<4> {
    let [batch, _, _] = landmarks.dims();

    let px = landmarks.clone().slice([0..batch, 0..NUM_LANDMARKS, 0..1])
        .reshape([batch, 1, 1, NUM_LANDMARKS]);
    let py = landmarks.clone().slice([0..batch, 0..NUM_LANDMARKS, 1..2])
        .reshape([batch, 1, 1, NUM_LANDMARKS]);

    let inside = px.clone().greater_equal_elem(0.0).int().mul(px.clone().lower_elem(1.0).int())
        .mul(py.clone().greater_equal_elem(0.0).int()).mul(py.clone().lower_elem(1.0).int()).float();

    let px = px.mul_scalar(SX as f32);
    let py = py.mul_scalar(SY as f32);

    let gx = Tensor::<1, Int>::arange(0..SX as i64, device).float().reshape([1, SX, 1, 1]);
    let gy = Tensor::<1, Int>::arange(0..SY as i64, device).float().reshape([1, 1, SY, 1]);

    let dx = gx.clone() - px.clone().floor().clamp_max((SX - 1) as f32);
    let dy = gy.clone() - py.clone().floor().clamp_max((SY - 1) as f32);
    
    let mask = dx.clone().abs().lower_equal_elem(1.0).float()
        * dy.clone().abs().lower_equal_elem(1.0).float() * inside;

    let off_x = (px - gx) * mask.clone();
    let off_y = (py - gy) * mask.clone();
    let conf = (dx.abs() + dy.abs()).clamp_max(1.0).mul_scalar(-0.5).add_scalar(1.0) * mask;

    Tensor::stack::<5>(vec![off_x, off_y, conf], 4)
        .reshape([batch, SX, SY, NUM_LANDMARKS * 3])
}

pub fn decode(output: &[f32]) -> Vec<Option<[f32; 2]>> {
    (0..NUM_LANDMARKS)
        .map(|k| {
            let (cell, conf) = (0..SX * SY)
                .map(|cell| (cell, output[cell * NUM_LANDMARKS * 3 + k * 3 + 2]))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();

            if conf <= 0.5 {
                return None;
            }

            let (cx, cy) = (cell / SY, cell % SY);
            let base = cell * NUM_LANDMARKS * 3 + k * 3;

            Some([
                (cx as f32 + output[base]) / SX as f32,
                (cy as f32 + output[base + 1]) / SY as f32,
            ])
        })
        .collect()
}