from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "迭代" / "GroceryViT_F42-Attention_v5" / "运行数据" / "train_models.py"), run_name="__main__")
