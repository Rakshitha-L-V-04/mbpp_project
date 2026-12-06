"""Model loading and text generation shared by all scripts.

Only one model is on the GPU at a time. Read the current model as
``common.model`` / ``common.MODEL_NAME``, not with
``from common import model``, because ``load_model`` replaces it.
"""

import gc
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# Short name (command line, file names) -> Hugging Face id
MODELS = {
    "qwen": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    # Gated: accept the licence on Hugging Face and log in first.
    "llama": "meta-llama/Llama-3.2-1B-Instruct",
}

# Decoding settings: the same for every model, setup and call.
# DO_SAMPLE = False gives greedy decoding (deterministic pass@1).
DO_SAMPLE = False
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_NEW_TOKENS = 512        # code replies
PLAN_MAX_NEW_TOKENS = 768   # plans in setups B and C

# Currently loaded model
tokenizer = None
model = None
MODEL_NAME = None


def load_model(name):
    """Load a model onto the GPU, freeing the previous one first.

    ``name`` is a short name ("qwen", "llama") or a full Hugging Face id.
    """
    global tokenizer, model, MODEL_NAME
    name = MODELS.get(name, name)
    unload_model()

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.float16,  # V100 has no fast bfloat16
        device_map="cuda",
    )
    model.eval()
    MODEL_NAME = name
    print(f"Loaded {name}")


def unload_model():
    """Free GPU memory before loading the next model."""
    global tokenizer, model, MODEL_NAME
    if model is not None:
        model = None
        tokenizer = None
        MODEL_NAME = None
        gc.collect()
        torch.cuda.empty_cache()


def decoding_settings():
    """Keyword arguments for every ``model.generate()`` call.

    Each model ships a generation_config.json with its own defaults
    (Qwen: top_k=20 and a repetition penalty; Llama: top_k=50). Unless
    they are overridden here, the two models would sample differently.
    top_k=0 and repetition_penalty=1.0 switch both off.
    """
    if not DO_SAMPLE:
        return {"do_sample": False, "temperature": None, "top_p": None,
                "top_k": None, "repetition_penalty": 1.0}
    return {"do_sample": True, "temperature": TEMPERATURE, "top_p": TOP_P,
            "top_k": 0, "repetition_penalty": 1.0}


def generate(messages, max_new_tokens=MAX_NEW_TOKENS, seed=None):
    """Send a chat to the current model.

    Returns the reply text plus cost numbers (tokens, seconds).
    """
    if model is None:
        raise RuntimeError("Call load_model(name) first")
    if seed is not None:
        set_seed(seed)

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    # The chat template already adds the start token: don't add it twice.
    inputs = tokenizer(prompt, return_tensors="pt",
                       add_special_tokens=False).to(model.device)

    # Llama has no pad token; fall back to the end-of-sequence token.
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            **decoding_settings(),
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    prompt_tokens = inputs["input_ids"].shape[1]
    new_ids = output[0][prompt_tokens:]
    return {
        "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": len(new_ids),
        "seconds": seconds,
        "hit_max_tokens": len(new_ids) >= max_new_tokens,
    }