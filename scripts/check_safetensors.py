from safetensors import safe_open

def main():
    model_path = "../assets/chinese-hubert-large/model.safetensors"
    try:
        with safe_open(model_path, framework="pt", device="cpu") as f:
            keys = f.keys()
            print(f"Total Keys: {len(keys)}")

            for key in keys:
                print(key)

    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりませんでした -> {model_path}")
    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    main()