use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    activation, conv1d, conv1d_no_bias, layer_norm, linear, Activation, Conv1d, Conv1dConfig,
    LayerNorm, Linear, VarBuilder,
};
use serde::Deserialize;

// --- Debug Helper ---
fn print_layout(name: &str, t: &Tensor) {
    let shape = t.dims();
    let stride = t.stride();
    let is_contig = t.is_contiguous();
    println!(
        "[DEBUG] {}: Shape{:?}, Stride{:?}, Contiguous: {}",
        name, shape, stride, is_contig
    );
}

// --- Config ---

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub hidden_act: String,
    pub intermediate_size: usize,
    pub layer_norm_eps: f64,
    pub conv_kernel: Vec<usize>,
    pub conv_stride: Vec<usize>,
    pub conv_dim: Vec<usize>,
    pub conv_bias: bool,
    pub num_feat_extract_layers: usize,
    pub num_conv_pos_embeddings: usize,
    pub num_conv_pos_embedding_groups: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            hidden_act: "gelu".to_string(),
            intermediate_size: 4096,
            layer_norm_eps: 1e-5,
            conv_kernel: vec![10, 3, 3, 3, 3, 2, 2],
            conv_stride: vec![5, 2, 2, 2, 2, 2, 2],
            conv_dim: vec![512, 512, 512, 512, 512, 512, 512],
            conv_bias: false,
            num_feat_extract_layers: 7,
            num_conv_pos_embeddings: 128,
            num_conv_pos_embedding_groups: 16,
        }
    }
}

// --- Components ---

struct HubertLayerNormConvLayer {
    conv: Conv1d,
    layer_norm: LayerNorm,
}

impl HubertLayerNormConvLayer {
    fn load(vb: VarBuilder, cfg: &Config, layer_idx: usize, in_channels: usize) -> Result<Self> {
        let out_channels = cfg.conv_dim[layer_idx];
        let kernel = cfg.conv_kernel[layer_idx];
        let stride = cfg.conv_stride[layer_idx];

        let conv_cfg = Conv1dConfig {
            padding: 0,
            stride,
            groups: 1,
            dilation: 1,
        };

        let conv_vb = vb.pp("conv");
        let conv = if cfg.conv_bias {
            conv1d(in_channels, out_channels, kernel, conv_cfg, conv_vb)?
        } else {
            conv1d_no_bias(in_channels, out_channels, kernel, conv_cfg, conv_vb)?
        };

        let layer_norm = layer_norm(out_channels, cfg.layer_norm_eps, vb.pp("layer_norm"))?;

        Ok(Self { conv, layer_norm })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv.forward(x)?;
        let x = x.transpose(1, 2)?;
        let x = self.layer_norm.forward(&x)?;
        let x = x.transpose(1, 2)?;
        let x = Activation::Gelu.forward(&x)?;
        Ok(x)
    }
}

struct FeatureExtractor {
    conv_layers: Vec<HubertLayerNormConvLayer>,
}

impl FeatureExtractor {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let mut conv_layers = Vec::with_capacity(cfg.num_feat_extract_layers);
        let prefix = "conv_layers";
        let mut in_channels = 1;

        for i in 0..cfg.num_feat_extract_layers {
            let layer_vb = vb.pp(format!("{}.{}", prefix, i).as_str());
            let layer = HubertLayerNormConvLayer::load(layer_vb, cfg, i, in_channels)?;
            in_channels = cfg.conv_dim[i];
            conv_layers.push(layer);
        }
        Ok(Self { conv_layers })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        if x.rank() == 2 {
            x = x.unsqueeze(1)?;
        }
        for layer in &self.conv_layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }
}

struct FeatureProjection {
    layer_norm: LayerNorm,
    projection: Linear,
}

impl FeatureProjection {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let layer_norm = layer_norm(
            cfg.conv_dim.last().unwrap().clone(),
            cfg.layer_norm_eps,
            vb.pp("layer_norm"),
        )?;
        let projection = linear(
            cfg.conv_dim.last().unwrap().clone(),
            cfg.hidden_size,
            vb.pp("projection"),
        )?;
        Ok(Self {
            layer_norm,
            projection,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.transpose(1, 2)?;
        let x = self.layer_norm.forward(&x)?;
        let x = self.projection.forward(&x)?;
        Ok(x)
    }
}

struct HubertPositionalConvEmbedding {
    conv: Conv1d,
    activation: Activation,
    num_pad_remove: usize,
}

impl HubertPositionalConvEmbedding {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let hidden_size = cfg.hidden_size;
        let kernel_size = cfg.num_conv_pos_embeddings;
        let groups = cfg.num_conv_pos_embedding_groups;

        let conv_vb = vb.pp("conv");

        // original0 -> weight_g (magnitude) [1, 1, K]
        let weight_g = conv_vb.get(
            (1, 1, kernel_size),
            "parametrizations.weight.original0"
        )?;

        // original1 -> weight_v (direction) [Hidden, Hidden/Groups, K]
        let weight_v = conv_vb.get(
            (hidden_size, hidden_size / groups, kernel_size),
            "parametrizations.weight.original1"
        )?;

        let norm_v = weight_v.sqr()?.sum_keepdim(2)?.sqrt()?;
        let weight = weight_v.broadcast_div(&norm_v)?;
        let weight = weight.broadcast_mul(&weight_g)?;

        let bias = conv_vb.get(hidden_size, "bias")?;

        let padding = kernel_size / 2;
        let conv_cfg = Conv1dConfig {
            padding,
            stride: 1,
            groups,
            dilation: 1,
        };

        let conv = Conv1d::new(weight, Some(bias), conv_cfg);
        let num_pad_remove = if kernel_size % 2 == 0 { 1 } else { 0 };

        Ok(Self {
            conv,
            activation: Activation::Gelu,
            num_pad_remove,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_t = x.transpose(1, 2)?;
        let mut hidden = self.conv.forward(&x_t)?;
        if self.num_pad_remove > 0 {
            let len = hidden.dim(2)?;
            hidden = hidden.narrow(2, 0, len - self.num_pad_remove)?;
        }
        hidden = self.activation.forward(&hidden)?;
        let output = hidden.transpose(1, 2)?;
        Ok(output)
    }
}

struct EncoderLayer {
    attn_q: Linear,
    attn_k: Linear,
    attn_v: Linear,
    attn_out: Linear,
    attn_ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_ln: LayerNorm,
    num_heads: usize,
    scale: f64,
}

impl EncoderLayer {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let hidden_size = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let head_dim = hidden_size / num_heads;

        let attn = vb.pp("attention");
        let q = linear(hidden_size, hidden_size, attn.pp("q_proj"))?;
        let k = linear(hidden_size, hidden_size, attn.pp("k_proj"))?;
        let v = linear(hidden_size, hidden_size, attn.pp("v_proj"))?;
        let out = linear(hidden_size, hidden_size, attn.pp("out_proj"))?;

        let attn_ln = layer_norm(hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm"))?;

        let ff = vb.pp("feed_forward");
        let fc1 = linear(hidden_size, cfg.intermediate_size, ff.pp("intermediate_dense"))?;
        let fc2 = linear(cfg.intermediate_size, hidden_size, ff.pp("output_dense"))?;
        let final_ln = layer_norm(hidden_size, cfg.layer_norm_eps, vb.pp("final_layer_norm"))?;

        Ok(Self {
            attn_q: q,
            attn_k: k,
            attn_v: v,
            attn_out: out,
            attn_ln,
            fc1,
            fc2,
            final_ln,
            num_heads,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = x.clone();
        let (b_sz, seq_len, hidden) = x.dims3()?;

        let q = self.attn_q.forward(x)?;
        let k = self.attn_k.forward(x)?;
        let v = self.attn_v.forward(x)?;

        // [Batch, Seq, Heads, HeadDim] -> [Batch, Heads, Seq, HeadDim]
        // Transposeが発生するとメモリが不連続になります。
        // candle(cpu)のmatmulはLHS, RHSともにcontiguousであることを要求する場合があるため、
        // ここで全て contiguous() にします。

        let q = q
            .reshape((b_sz, seq_len, self.num_heads, hidden / self.num_heads))?
            .transpose(1, 2)?
            .contiguous()?; // 修正: LHSもcontiguousにする

        let k = k
            .reshape((b_sz, seq_len, self.num_heads, hidden / self.num_heads))?
            .transpose(1, 2)?;
        // Kはまだcontiguousにしなくても、次のtransposeでどうせ崩れるので保留

        let v = v
            .reshape((b_sz, seq_len, self.num_heads, hidden / self.num_heads))?
            .transpose(1, 2)?
            .contiguous()?; // 修正: RHSになるVもcontiguousにする

        // K^T: [Batch, Heads, HeadDim, Seq]
        // ここで転置してcontiguousにする
        let k_t = k.transpose(2, 3)?.contiguous()?;

        // デバッグログ (テスト時のみ出力)
        #[cfg(test)]
        {
            // print_layout("Q (LHS)", &q);
            // print_layout("K^T (RHS)", &k_t);
        }

        let attn_weights = (q.matmul(&k_t)? * self.scale)?;
        let attn_weights = candle_nn::ops::softmax(&attn_weights, D::Minus1)?;

        let attn_output = attn_weights.matmul(&v)?;

        let attn_output = attn_output
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, hidden))?;

        let attn_output = self.attn_out.forward(&attn_output)?;

        let x = (residual + attn_output)?;
        let x = self.attn_ln.forward(&x)?;

        let residual = x.clone();
        let x = self.fc1.forward(&x)?;
        let x = Activation::Gelu.forward(&x)?;
        let x = self.fc2.forward(&x)?;

        let x = (residual + x)?;
        let x = self.final_ln.forward(&x)?;

        Ok(x)
    }
}

struct HubertEncoder {
    pos_conv_embed: HubertPositionalConvEmbedding,
    layer_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
}

impl HubertEncoder {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let pos_conv_embed = HubertPositionalConvEmbedding::load(vb.pp("pos_conv_embed"), cfg)?;
        let layer_norm = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm"))?;

        let mut layers = Vec::new();
        let layers_vb = vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            let layer = EncoderLayer::load(layers_vb.pp(i.to_string()), cfg)?;
            layers.push(layer);
        }

        Ok(Self {
            pos_conv_embed,
            layer_norm,
            layers,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pos = self.pos_conv_embed.forward(x)?;
        let mut x = (x + pos)?;

        x = self.layer_norm.forward(&x)?;

        for layer in &self.layers {
            x = layer.forward(&x)?;
        }

        Ok(x)
    }
}

// --- Main Model ---

pub struct HubertModel {
    feature_extractor: FeatureExtractor,
    feature_projection: FeatureProjection,
    encoder: HubertEncoder,
}

impl HubertModel {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let feature_extractor = FeatureExtractor::load(vb.pp("feature_extractor"), cfg)?;
        let feature_projection = FeatureProjection::load(vb.pp("feature_projection"), cfg)?;
        let encoder = HubertEncoder::load(vb.pp("encoder"), cfg)?;

        Ok(Self {
            feature_extractor,
            feature_projection,
            encoder,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.feature_extractor.forward(x)?;
        let x = self.feature_projection.forward(&x)?;
        let x = self.encoder.forward(&x)?;
        Ok(x)
    }
}

// --- Unit Tests ---
#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn get_dummy_config() -> Config {
        Config::default()
    }

    // 1. FeatureExtractor の単体テスト
    #[test]
    fn test_feature_extractor() -> Result<()> {
        let device = Device::Cpu;
        let cfg = get_dummy_config();

        // 重みロードの代わりに、ゼロ初期化されたVarBuilderを使用
        let vb = VarBuilder::zeros(DType::F32, &device);
        let fe = FeatureExtractor::load(vb, &cfg)?;

        // Input: [Batch, Length] = [1, 16000] (1秒)
        let input = Tensor::randn(0f32, 1f32, (1, 16000), &device)?;
        let output = fe.forward(&input)?;

        println!("FeatureExtractor Output: {:?}", output.shape());
        // HuBERT base (conv strides: 5,2,2,2,2,2,2 -> total 320)
        // 16000 / 320 = 50 frames
        // Output: [1, 512, 49] or similar (padding logic dependent)
        assert_eq!(output.dims()[0], 1);
        assert_eq!(output.dims()[1], 512); // Last conv dim
        Ok(())
    }

    // 2. PositionalEmbedding の単体テスト
    #[test]
    fn test_positional_embedding() -> Result<()> {
        let device = Device::Cpu;
        let cfg = get_dummy_config();
        let vb = VarBuilder::zeros(DType::F32, &device);

        // Load with dummy weights
        // VarBuilder::zeros will return zeros for any key requested.
        // But weight_v needs to be valid for normalization (avoid div by zero).
        // For simple structure test, zeros might cause NaN in forward, but let's check structure load first.
        // To properly test math, we might need initialization, but let's see if it builds.
        let pos = HubertPositionalConvEmbedding::load(vb, &cfg)?;

        // Input: [Batch, Seq, Hidden]
        let input = Tensor::randn(0f32, 1f32, (1, 50, 1024), &device)?;
        let output = pos.forward(&input)?;

        println!("PosEmbedding Output: {:?}", output.shape());
        assert_eq!(output.dims(), &[1, 50, 1024]);
        Ok(())
    }

    // 3. EncoderLayer の単体テスト (Stride問題の再現・確認)
    #[test]
    fn test_encoder_layer_forward() -> Result<()> {
        let device = Device::Cpu;
        let cfg = get_dummy_config();
        let vb = VarBuilder::zeros(DType::F32, &device);

        let layer = EncoderLayer::load(vb, &cfg)?;

        // Input: [Batch, Seq, Hidden]
        let input = Tensor::randn(0f32, 1f32, (1, 50, 1024), &device)?;

        println!(">>> Testing EncoderLayer Forward (MatMul Check)...");
        // ここでエラー(MatMulUnexpectedStriding)が起きなければ修正成功
        let output = layer.forward(&input)?;

        println!("EncoderLayer Output: {:?}", output.shape());
        assert_eq!(output.dims(), &[1, 50, 1024]);
        Ok(())
    }
}