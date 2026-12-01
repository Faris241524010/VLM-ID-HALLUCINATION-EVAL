"""
prepare_dataset.py
Menyusun manifest dataset deterministik (random_seed = 42) dari MSCOCO 2014 val2014:
- Memfilter gambar valid dengan >= 3 kategori objek unik (Kriteria Inklusi Modul 08)
- Memilih 500 gambar secara deterministik
- Membangun 6 pertanyaan POPE per gambar (3 positif + 3 negatif: random, popular, adversarial)
- Melakukan group splitting berbasis image_id: 10% Validation Pool (50 gambar) & 90% Test Set (450 gambar)
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from PIL import Image


def is_valid_image(image_path: str) -> bool:
    if not os.path.exists(image_path):
        return False
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Prepare deterministic POPE manifest for MSCOCO val2014")
    parser.add_argument("--annotations_file", type=str, required=True, help="Path ke instances_val2014.json")
    parser.add_argument("--images_dir", type=str, required=True, help="Direktori gambar val2014")
    parser.add_argument("--config", type=str, default="configs/config.json")
    parser.add_argument("--output_manifest", type=str, default="data/dataset_manifest.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = cfg["random_seed"]
    rng = random.Random(seed)

    with open(args.annotations_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    all_categories = sorted(list(cat_id_to_name.values()))
    img_id_to_info = {img["id"]: img for img in coco["images"]}

    img_to_cats = defaultdict(set)
    cat_freq = Counter()
    co_occurrence = defaultdict(Counter)

    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        cat_name = cat_id_to_name[ann["category_id"]]
        img_to_cats[img_id].add(cat_name)

    for img_id, cats in img_to_cats.items():
        for c in cats:
            cat_freq[c] += 1
            for c2 in cats:
                if c != c2:
                    co_occurrence[c][c2] += 1

    eligible_img_ids = []
    for img_id in sorted(img_to_cats.keys()):
        if len(img_to_cats[img_id]) >= cfg["dataset"]["min_unique_categories"]:
            file_name = img_id_to_info[img_id]["file_name"]
            if is_valid_image(os.path.join(args.images_dir, file_name)):
                eligible_img_ids.append(img_id)

    total_select = cfg["dataset"]["total_selected_images"]
    if len(eligible_img_ids) < total_select:
        raise ValueError(f"Jumlah gambar memenuhi syarat ({len(eligible_img_ids)}) kurang dari {total_select}.")

    selected_img_ids = sorted(rng.sample(eligible_img_ids, total_select))
    shuffled_ids = list(selected_img_ids)
    rng.shuffle(shuffled_ids)

    val_count = int(total_select * cfg["dataset"]["split_ratio"]["validation_pool"])
    val_ids = set(shuffled_ids[:val_count])

    popular_ranking = [c for c, _ in cat_freq.most_common()]
    manifest_records = []

    for img_id in selected_img_ids:
        split_name = "validation" if img_id in val_ids else "test"
        present_cats = sorted(list(img_to_cats[img_id]))
        absent_cats = [c for c in all_categories if c not in img_to_cats[img_id]]

        pos_samples = rng.sample(present_cats, 3)

        # 1. Random negative
        neg_random = rng.choice(absent_cats)

        # 2. Popular negative (objek terpopuler yang tidak ada pada gambar)
        neg_popular = next(c for c in popular_ranking if c in absent_cats and c != neg_random)

        # 3. Adversarial negative (objek dengan co-occurrence tertinggi terhadap objek gambar)
        co_scores = Counter()
        for p in present_cats:
            for cand, cnt in co_occurrence[p].items():
                if cand in absent_cats and cand not in (neg_random, neg_popular):
                    co_scores[cand] += cnt
        if co_scores:
            neg_adversarial = co_scores.most_common(1)[0][0]
        else:
            remaining_absent = [c for c in absent_cats if c not in (neg_random, neg_popular)]
            neg_adversarial = rng.choice(remaining_absent)

        questions = []
        for idx, obj in enumerate(pos_samples):
            questions.append({
                "question_id": f"{img_id}_pos_{idx+1}",
                "object_en": obj,
                "ground_truth": "Yes",
                "probing_type": "positive"
            })

        neg_items = [
            ("random", neg_random),
            ("popular", neg_popular),
            ("adversarial", neg_adversarial)
        ]
        for idx, (ptype, obj) in enumerate(neg_items):
            questions.append({
                "question_id": f"{img_id}_neg_{ptype}_{idx+1}",
                "object_en": obj,
                "ground_truth": "No",
                "probing_type": f"negative_{ptype}"
            })

        manifest_records.append({
            "image_id": img_id,
            "file_name": img_id_to_info[img_id]["file_name"],
            "split": split_name,
            "present_categories": present_cats,
            "questions": questions
        })

    output_payload = {
        "metadata": {
            "source": cfg["dataset"]["source"],
            "random_seed": seed,
            "total_images": len(manifest_records),
            "validation_images": sum(1 for r in manifest_records if r["split"] == "validation"),
            "test_images": sum(1 for r in manifest_records if r["split"] == "test"),
            "total_questions": sum(len(r["questions"]) for r in manifest_records)
        },
        "samples": manifest_records
    }

    os.makedirs(os.path.dirname(args.output_manifest), exist_ok=True)
    with open(args.output_manifest, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Manifest berhasil dibuat: {args.output_manifest}")
    print(json.dumps(output_payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
