use jpreprocess::{JPreprocess, JPreprocessConfig, SystemDictionaryConfig};
use jpreprocess::kind::JPreprocessDictionaryKind;
use jpreprocess::DefaultTokenizer; // 追加: 具体的な型をインポート
use std::path::PathBuf;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum TextProcessingError {
    #[error("Dictionary loading failed: {0}")]
    DictLoadError(String),
    #[error("Preprocessing failed: {0}")]
    ProcessError(String),
}

// 修正1: ジェネリクス <T> を削除し、具体的な型を指定してシンプルにします
pub struct TextProcessor {
    processor: JPreprocess<DefaultTokenizer>,
}

impl TextProcessor {
    /// 辞書のパスを指定してプロセッサを初期化
    pub fn new() -> Result<Self, TextProcessingError> {
        let config = JPreprocessConfig {
            dictionary: SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic),
            user_dictionary: None,
        };

        // ここで生成されるのは JPreprocess<DefaultTokenizer> です
        let processor = JPreprocess::from_config(config)
            .map_err(|e| TextProcessingError::DictLoadError(e.to_string()))?;

        Ok(Self { processor })
    }

    pub fn text_to_phones(&self, text: &str) -> Result<Vec<String>, TextProcessingError> {
        let labels = self.processor
            .extract_fullcontext(text)
            .map_err(|e| TextProcessingError::ProcessError(e.to_string()))?;

        let mut phones = Vec::new();
        for label in labels {
            // 修正2: label は Label構造体なので、文字列解析関数に渡すために文字列表現に戻します
            if let Some(phoneme) = parse_phoneme_from_label(&label.to_string()) {
                phones.push(phoneme);
            }
        }

        Ok(phones)
    }
}

fn parse_phoneme_from_label(label: &str) -> Option<String> {
    // OpenJTalkのラベル形式: p1^p2-p3+p4=p5...
    let parts: Vec<&str> = label.split(&['^', '-', '+', '=', '/'][..]).collect();
    if parts.len() > 3 {
        // p3 (現在の音素) を返す
        return Some(parts[2].to_string());
    }
    None
}

// --- テストコード ---
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_text_to_phones_hello() {
        let processor = TextProcessor::new().expect("Failed to initialize processor");

        let text = "こんにちは";
        let phones = processor.text_to_phones(text).expect("Failed to process text");

        println!("Phonemes: {:?}", phones);

        // "こんにちは" -> k, o, n, n, i, ch, i, w, a ...
        assert!(phones.contains(&"k".to_string()));
        assert!(phones.contains(&"o".to_string()));
    }
}