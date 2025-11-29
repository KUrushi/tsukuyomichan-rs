import os
from huggingface_hub import snapshot_download
from transformers import HubertModel
from safetensors.torch import save_file

def prepare_hubert():
    model_id = "TencentGameMate/chinese-hubert-large"
    output_dir = "../assets/chinese-hubert-large"

    print(f"🚀 Starting preparation for {model_id}...")

    # 1. Download (必要なファイルのみ)
    # allow_patterns で巨大な不要ファイルなどを除外できます
    print("⬇️  Downloading model...")
    snapshot_download(
        repo_id=model_id,
        local_dir=output_dir,
        allow_patterns=["config.json", "pytorch_model.bin"],
        local_dir_use_symlinks=False  # 実ファイルを配置
    )

    # 2. Convert to Safetensors
    print("🔄 Converting to Safetensors...")
    model_path = os.path.join(output_dir, "model.safetensors")

    # 既に変換済みならスキップするロジックを入れても良いですが、
    # ここでは常に最新の状態を保証するために上書きします。
    model = HubertModel.from_pretrained(output_dir)
    state_dict = model.state_dict()

    save_file(state_dict, model_path)

    # オリジナルのbinファイルはもう不要なので削除しても良いですが、
    # バックアップとして残すかはお好みで（Dockerイメージ軽量化なら削除推奨）
    # os.remove(os.path.join(output_dir, "pytorch_model.bin"))

    print(f"✅ Done! Model saved to: {model_path}")

if __name__ == "__main__":
    prepare_hubert()

