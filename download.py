"""Download MBPP and both models into the Hugging Face cache.

Run this ONCE on the login node (head2): GPU nodes may have no internet.
Set the same HF_HOME as the job scripts first:
    export HF_HOME=/scratch/vep66zip/hf_cache
"""

from datasets import load_dataset
from huggingface_hub import snapshot_download

from common import MODELS   # safe: importing common loads no model


def main():
    # 1. MBPP: sanitized version, test split
    ds = load_dataset("google-research-datasets/mbpp", "sanitized",
                      split="test")
    print("Number of tasks:", len(ds))
    print("Fields:", ds.column_names)
    print("\nExample task:")
    print("task_id:", ds[1]["task_id"])
    print("prompt:", ds[1]["prompt"])
    print("tests:", ds[1]["test_list"])

    # 2. Both models (download only, nothing goes onto a GPU)
    for short, model_id in MODELS.items():
        path = snapshot_download(
            model_id, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        print(f"\n{short}: {model_id} saved in: {path}")


if __name__ == "__main__":
    main()
