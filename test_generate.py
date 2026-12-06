"""Quick check that each model loads and answers.

    python test_generate.py          # both models
    python test_generate.py llama    # only one
"""

import sys

import common


def main():
    models = sys.argv[1:] or list(common.MODELS)
    for key in models:
        common.load_model(key)
        # The model's own defaults; common.decoding_settings() overrides
        # temperature, top_p, top_k and repetition_penalty.
        print("model defaults:", common.model.generation_config)
        print("used instead:", common.decoding_settings())

        result = common.generate(
            [{"role": "user",
              "content": "Write a Python function that adds two numbers."}],
            seed=0,
        )
        print(result["text"])
        print("---")
        print("model:", common.MODEL_NAME)
        print("prompt tokens:", result["prompt_tokens"])
        print("completion tokens:", result["completion_tokens"])
        print("seconds:", round(result["seconds"], 2))
        print("cut off:", result["hit_max_tokens"])
        print("=" * 60)


if __name__ == "__main__":
    main()
