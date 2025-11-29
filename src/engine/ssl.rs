use anyhow::{Error as E, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use std::path::PathBuf;


use crate::engine::hubert::{Config, HubertModel};

pub struct SSLModel {
    model: HubertModel,
    device: Device,
}

impl SSLModel {
    pub fn new(model_dir: PathBuf, device: &Device) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_connect = std::fs::read_to_string(&config_path)
            .map_err(|e| E::msg(format!("Failed to read config: {}", e)))?;
        let config: Config = serde_json::from_str(&config_connect)?;
        let weights_path = model_dir.join("model.safetensors");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], candle_core::DType::F32, device)?
        };

        let model = HubertModel::load(vb, &config)?;

        Ok(Self {
            model,
            device: device.clone(),
        })
    }


    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.model.forward(input).map_err(E::msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_load_ssl_model() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let model_dir = root.join("assets").join("chinese-hubert-large");

        println!("\n=== PATH DEBUGGING ===");
        println!("Project Root: {:?}", root);
        println!("Looking for model at: {:?}", model_dir);

        // 2. ディレクトリの存在確認
        if !model_dir.exists() {
            panic!("❌ Directory does not exist: {:?}", model_dir);
        } else {
            println!("✅ Directory exists!");
        }

        println!("--- Directory Contents ---");
        match std::fs::read_dir(&model_dir) {
            Ok(entries) => {
                for entry in entries {
                    if let Ok(entry) = entry {
                        println!(" - {:?}", entry.file_name());
                    }
                }
            }
            Err(e) => panic!("❌ Failed to read directory: {}", e),
        }
        println!("======================\n");
        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            panic!("❌ config.json NOT found at: {:?}", config_path);
        }

        let device = Device::Cpu;

        let ssl = SSLModel::new(model_dir.clone(), &device).expect("Failed to load SSL Model");
        let dummy_input = Tensor::zeros((1, 16000), candle_core::DType::F32, &device).expect("Input Tensorが生成できませんでした");

        let output = ssl.forward(&dummy_input).expect("Failed to run forward pass");
        println!("Output shape: {:?}", output.shape());

        assert_eq!(output.dims().len(), 3);
        assert_eq!(output.dims()[2], 1024);
    }
}