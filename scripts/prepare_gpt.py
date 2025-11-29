import os
import torch
import yaml
import json
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

def prepare_gpt():
    # 公式の学習済みモデルリポジトリ
    repo_id = "lj1995/GPT-SoVITS"
    local_dir = "../assets/GPT_SoVITS_Pretrained"

    print(f"🚀 Downloading GPT-SoVITS pretrained models from {repo_id}...")

    # 必要なファイルのみダウンロード
    # ARモデル(GPT)は "s1bert..." という名前です
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        allow_patterns=[
            "s1bert25hz-2kh-longer-epoch=6000.ckpt",
            "GPT_SoVITS/configs/s1encode.yaml"
        ],
        local_dir_use_symlinks=False
    )

    # パス設定
    ckpt_path = os.path.join(local_dir, "s1bert25hz-2kh-longer-epoch=6000.ckpt")
    config_yaml_path = os.path.join(local_dir, "GPT_SoVITS/configs/s1encode.yaml")

    output_model_path = os.path.join(local_dir, "ar_model.safetensors")
    output_config_path = os.path.join(local_dir, "ar_config.json")

    print("🔄 Converting CKPT to Safetensors...")

    # CKPTロード
    # map_location="cpu" でGPUがなくても動くようにします
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # state_dictの抽出
    # Lightningの場合、"state_dict" キーに入っています
    state_dict = checkpoint["state_dict"]

    # 重みキーの修正 (Rustで扱いやすくするため)
    # 例: "model.embedding.weight" -> "embedding.weight" のようにprefixを除去すると楽ですが、
    # 今回はそのまま保存して、Rust側でprefix処理してもOKです。
    # ここではそのまま保存します。

    save_file(state_dict, output_model_path)
    print(f"✅ Model saved to {output_model_path}")

    # Config (YAML) を JSON に変換
    print("🔄 Converting YAML Config to JSON...")
    with open(config_yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # ARモデルの設定は 'model' キー以下にあります (t2s_model)
    # 必要な部分だけ抽出しても良いですが、一旦全体を保存します
    with open(output_config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    print(f"✅ Config saved to {output_config_path}")

if __name__ == "__main__":
    prepare_gpt()