"""Convert merged safetensors (or the stock model) to .litertlm. TRAINING PC ONLY (Linux).

  python export/convert.py --model unsloth/gemma-4-E2B-it --out export/out/stock-wi8
  python export/convert.py --model train/out/merged --out export/out/ft-wi8
  python export/convert.py --model train/out/merged --out export/out/ft-wi4 --recipe dynamic_wi4b32_afp32
"""
import argparse

from litert_torch.generative.export_hf.export import export


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face name or merged model folder")
    p.add_argument("--out", required=True)
    # For int4 use the blockwise recipe: litert-torch warns the channelwise one can badly degrade small models.
    p.add_argument("--recipe", default="dynamic_wi8_afp32", choices=["dynamic_wi8_afp32", "dynamic_wi4b32_afp32"])
    p.add_argument("--cache-length", type=int, default=4096, help="must hold prompt plus answer")
    p.add_argument("--template", default="community", choices=["community", "checkpoint"],
                   help="chat template: the litert-community one, or the model folder's own")
    p.add_argument("--task", default="auto", help="try image_text_to_text if auto fails")
    a = p.parse_args()

    options = dict(model=a.model, output_dir=a.out, task=a.task, quantization_recipe=a.recipe,
                   cache_length=a.cache_length, externalize_embedder=True, bundle_litert_lm=True)
    if a.template == "community":
        options["jinja_chat_template_override"] = "litert-community/gemma-4-E2B-it-litert-lm"
    else:
        options["jinja_chat_template_override"] = ""
        options["litert_lm_llm_metadata_override"] = "none"
    export(**options)
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
