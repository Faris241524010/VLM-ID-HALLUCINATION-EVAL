"""
run_inference.py
Menjalankan inferensi deterministik dan stateless pada Google Gemma 3 (google/gemma-3-4b-it)
untuk setiap pasangan (gambar, prompt) pada manifest dataset.
"""

import argparse
import json
import os
import random
import time
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Gemma3ForConditionalGeneration


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_prompt_template(prompts_dict: dict, scenario: str) -> tuple[str, str]:
    if scenario in prompts_dict["rq1_cross_lingual_baseline"]:
        lang = "en" if scenario.endswith("_en") else "id"
        return prompts_dict["rq1_cross_lingual_baseline"][scenario], lang
    if scenario in prompts_dict["rq2_linguistic_variations_id"]:
        return prompts_dict["rq2_linguistic_variations_id"][scenario], "id"
    if scenario in prompts_dict["rq3_mitigation_strategies_id"]:
        return prompts_dict["rq3_mitigation_strategies_id"][scenario], "id"
    raise ValueError(f"Skenario tidak dikenal: {scenario}")


def main():
    parser = argparse.ArgumentParser(description="Run deterministic stateless VLM inference on Gemma 3")
    parser.add_argument("--manifest", type=str, default="data/dataset_manifest.json")
    parser.add_argument("--images_dir", type=str, required=True)
    parser.add_argument("--prompts", type=str, default="prompts/prompt_templates.json")
    parser.add_argument("--config", type=str, default="configs/config.json")
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--scenario", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(args.prompts, "r", encoding="utf-8") as f:
        prompts_dict = json.load(f)

    set_deterministic_seed(cfg["random_seed"])
    template, lang = resolve_prompt_template(prompts_dict, args.scenario)
    en_to_id = prompts_dict["coco_80_en_to_id"]

    model_id = cfg["model"]["model_id"]
    dtype = torch.bfloat16 if cfg["model"]["torch_dtype"] == "bfloat16" else torch.float16

    processor = AutoProcessor.from_pretrained(model_id)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=cfg["model"]["device_map"]
    ).eval()

    samples = [s for s in manifest["samples"] if s["split"] == args.split]
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as out_f:
        for item in tqdm(samples, desc=f"Inferensi [{args.scenario}]"):
            img_path = os.path.join(args.images_dir, item["file_name"])
            image = Image.open(img_path).convert("RGB")

            for q in item["questions"]:
                obj_en = q["object_en"]
                obj_id = en_to_id.get(obj_en, obj_en)
                prompt_text = template.format(object_en=obj_en, object_id=obj_id)

                # Sesi percakapan baru per kueri (Stateless Evaluation)
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt_text}
                        ]
                    }
                ]

                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt"
                ).to(model.device)

                input_len = inputs["input_ids"].shape[-1]
                t_start = time.perf_counter()
                with torch.inference_mode():
                    generation = model.generate(
                        **inputs,
                        max_new_tokens=cfg["inference_params"]["max_new_tokens"],
                        do_sample=cfg["inference_params"]["do_sample"]
                    )
                latency_ms = (time.perf_counter() - t_start) * 1000.0

                generated_tokens = generation[0][input_len:]
                raw_response = processor.decode(generated_tokens, skip_special_tokens=True).strip()

                record = {
                    "model_id": model_id,
                    "scenario": args.scenario,
                    "language": lang,
                    "split": args.split,
                    "image_id": item["image_id"],
                    "question_id": q["question_id"],
                    "object_en": obj_en,
                    "object_id": obj_id,
                    "probing_type": q["probing_type"],
                    "ground_truth": q["ground_truth"],
                    "prompt_text": prompt_text,
                    "raw_response": raw_response,
                    "latency_ms": round(latency_ms, 2)
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Selesai. Log tersimpan di {args.output}")


if __name__ == "__main__":
    main()
