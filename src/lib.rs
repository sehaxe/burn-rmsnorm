//! # burn-rmsnorm - RMS Normalization for Burn
//!
//! | Reference | What |
//! |-----------|------|
//! | Zhang & Sennrich 2019 | Root mean square layer normalization |
//!
//! > Paper: [RMSNorm](https://arxiv.org/abs/1910.07467).
//! > Used in LLaMA, Mistral, Qwen, DeepSeek, Gemma.
use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::tensor::{backend::Backend, Tensor};

/// RMS normalization layer: `x / RMS(x) * weight`.
#[derive(Module, Debug)]
pub struct RMSNorm<B: Backend> {
    pub weight: Param<Tensor<B, 1>>,
    eps: f32,
}

impl<B: Backend> RMSNorm<B> {
    pub fn new(d_model: usize, eps: f32, device: &B::Device) -> Self {
        Self {
            weight: Initializer::Ones.init([d_model], device),
            eps,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, _, d] = x.dims();
        // eps inside the sqrt (LLaMA/HF convention): x / sqrt(mean(x^2) + eps)
        let rms = x
            .clone()
            .powf_scalar(2.0)
            .mean_dim(2)
            .add_scalar(self.eps)
            .sqrt();
        (x / rms) * self.weight.val().reshape([1, 1, d])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;
    use burn_ndarray::{NdArray, NdArrayDevice};
    type B = NdArray;
    fn dev() -> NdArrayDevice {
        NdArrayDevice::default()
    }

    #[test]
    fn forward_shape() {
        let norm = RMSNorm::new(64, 1e-5, &dev());
        let x = Tensor::<B, 3>::random([2, 16, 64], Distribution::Default, &dev());
        assert_eq!(norm.forward(x).dims(), [2, 16, 64]);
    }

    #[test]
    fn unit_variance() {
        let norm = RMSNorm::new(32, 1e-5, &dev());
        let x = Tensor::<B, 3>::ones([1, 8, 32], &dev());
        let y = norm.forward(x);
        let vals: Vec<f32> = y
            .powf_scalar(2.0)
            .mean_dim(2)
            .into_data()
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for &v in &vals {
            assert!((v - 1.0).abs() < 0.01, "RMS should be ~1, got {v}");
        }
    }

    #[test]
    fn zero_input_no_nan() {
        // eps is inside the sqrt: sqrt(0 + eps) != 0, so zeros never divide by 0.
        let norm = RMSNorm::new(16, 1e-5, &dev());
        let x = Tensor::<B, 3>::zeros([1, 4, 16], &dev());
        let y = norm.forward(x);
        let vals: Vec<f32> = y
            .into_data()
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert!(vals.iter().all(|v| v.is_finite() && v.abs() < 1.0));
    }
}
