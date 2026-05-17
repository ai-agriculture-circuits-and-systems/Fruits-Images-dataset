#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 Fruits Images Dataset_Object Detection（YOLO bbox）标准化为与 Strawberry 相同的 PV 风格结构。

输入：
  Fruits Images Dataset_Object Detection/
    Train File/Train File/*.jpg|*.jpeg|*.png + *.txt
    Test File/Test File/*.jpg|*.jpeg|*.png  + *.txt

注意：
- YOLO 标注里 class id 全为 0。此脚本将从 txt/图片文件名中提取“水果类别名”来确定 category。
- 每张图生成整图级 CSV/JSON 与 COCO 合并文件（per-image JSON 为 COCO-style single-image）。

输出（PV 统一风格）：
  <root>/
    strawberries/<fruit>/color/{images,csv,json,sets}/
    strawberries/labelmap.json
    annotations/combined_instances_{train,val,test}.json
    annotations/combined_color_instances_{train,val,test}.json
    data/origin/raw_yolo/{Train File,Test File,...}/
    README.md
    LICENSE
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import uuid
from pathlib import Path

from PIL import Image


def norm_class_name(s: str) -> str:
    # 把诸如 " Apple" / "Hog Pulm" 统一到 "apple" / "hogpulm"
    s = (s or "").strip()
    s = "".join(s.split())  # remove all whitespace
    s = s.replace("-", "_")
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", s)
    s = s.strip("_").lower()
    return s


def norm_key_from_stem(stem: str) -> str:
    # 仅用于匹配同一张图：图片名和 txt 名可能空格不同
    return "".join((stem or "").split()).lower()


def extract_fruit_from_txt_stem(stem: str) -> str:
    # 形如 "01_ Apple" or "08_HogPlum"
    if "_" not in stem:
        return stem
    _, fruit_part = stem.split("_", 1)
    return norm_class_name(fruit_part)


def bbox_from_yolo_xywh(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    # YOLO: xc,yc,w,h normalized in [0,1]
    x = (xc - w / 2.0) * img_w
    y = (yc - h / 2.0) * img_h
    bw = w * img_w
    bh = h * img_h

    x0 = int(round(x))
    y0 = int(round(y))
    bw_i = int(round(bw))
    bh_i = int(round(bh))

    # clip and fix degenerate boxes
    x0 = max(0, min(x0, img_w - 1))
    y0 = max(0, min(y0, img_h - 1))
    bw_i = max(1, min(bw_i, img_w - x0))
    bh_i = max(1, min(bh_i, img_h - y0))

    return x0, y0, bw_i, bh_i


def write_labelmap(out_path: Path, classes: list[str]):
    # labelmap 与 Strawberry 一致：background + N 类
    lm = [
        {"object_id": 0, "label_id": 0, "keyboard_shortcut": "0", "object_name": "background"},
    ]
    for i, name in enumerate(classes, start=1):
        lm.append(
            {
                "object_id": i,
                "label_id": i,
                "keyboard_shortcut": str(i),
                "object_name": name,
            }
        )
    out_path.write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding="utf-8")


def big_cat_id(label_id: int) -> int:
    return 2000000000 + int(label_id)


def build_readme(root: Path, classes: list[str], counts: dict[str, int], meta: dict[str, str]) -> str:
    # 轻量模版：尽量保持 Strawberry README 的结构与信息密度
    total = counts["total"]
    train_n = counts["train"]
    val_n = counts["val"]
    test_n = counts["test"]
    n_classes = len(classes)

    class_list = ", ".join(classes)
    year = meta.get("year", "2025")
    contributor = meta.get("contributor", "standardization")

    return f"""# Fruits Object Detection Dataset (Standardized)

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](#changelog)

Standardized fruits dataset for **fruit category detection** (**multi-class bbox**).
It is converted into the same standardized PV layout used across this database (see `scripts/` and the generated `annotations/`).

- Original export: YOLO txt labels (class id in label files is always 0; category is extracted from file names)
- Task: detection (fruit categories)
- Modality: RGB
- Images: {total} total (train {train_n} / val {val_n} / test {test_n})
- Classes: {n_classes}
- Class names: {class_list}
- Annotations: per-image CSV + JSON; COCO format available (generated)
- License: CC BY 4.0 (see `LICENSE`)

## TL;DR
- Task: detection (fruit categories)
- Platform: ground (field/handheld)
- Real/Synthetic: real
- Annotations: pixel bboxes (COCO-style JSON + CSV)

## Dataset structure
```
{root.name}/
├── strawberries/
│   ├── <fruit>/color/
│   │   ├── csv/
│   │   ├── json/
│   │   ├── images/
│   │   └── sets/
│   └── labelmap.json
├── annotations/
│   ├── combined_instances_train.json
│   ├── combined_instances_val.json
│   └── combined_instances_test.json
└── data/origin/
    └── raw_yolo/
```

## Annotation schema
- Per-image JSON is a COCO-style single-image file:
  - `images` : one image entry
  - `annotations`: one or more bbox annotations
  - `categories`: only the classes present in this image (single class for this dataset)
- CSV rows:
  - `#item,x,y,width,height,label`

## Download
- Local files live in this directory; see `data/origin/raw_yolo/` for the preserved original export.

## Quick start
Use `strawberries/<fruit>/color/` for training pipelines that expect this PV layout.

## License
See `LICENSE`.

## Citation
- If you use this dataset, please cite the original dataset source and the conversion workflow.

## Changelog
- Converted into PV layout + COCO merged annotations.
- Conversion year: {year}
- Contributor: {contributor}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-ratio", type=float, default=0.15, help="从 Train File 中切分 val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="覆盖已生成的输出目录（谨慎）")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    train_dir = root / "Train File" / "Train File"
    test_dir = root / "Test File" / "Test File"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"缺少 Train/Test 目录：{train_dir} 或 {test_dir}")

    out_main = root / "strawberries"
    ann_dir = root / "annotations"
    origin_dir = root / "data" / "origin" / "raw_yolo"

    if args.force and out_main.exists():
        shutil.rmtree(out_main)
    if args.force and ann_dir.exists():
        shutil.rmtree(ann_dir)

    out_main.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    (root / "data" / "origin").mkdir(parents=True, exist_ok=True)

    # 1) 扫描类名（从 txt stem 提取：01_ Apple.txt -> apple）
    train_txts = sorted(train_dir.glob("*.txt"))
    test_txts = sorted(test_dir.glob("*.txt"))
    all_txts = train_txts + test_txts
    if not all_txts:
        raise RuntimeError("未找到任何 .txt 标注文件")

    classes_set = set()
    for p in all_txts:
        cls = extract_fruit_from_txt_stem(p.stem)
        if cls:
            classes_set.add(cls)
    classes = sorted(classes_set)
    if not classes:
        raise RuntimeError("未解析到类别名")

    # 2) 归档原始数据（保留完整信息）
    if not origin_dir.exists():
        origin_dir.mkdir(parents=True, exist_ok=True)
    # 如果已存在，避免覆盖：直接跳过移动，但仍然切到 origin 下的目录
    moved_marker = origin_dir / ".moved_marker"
    origin_train_dir = origin_dir / "Train File" / "Train File"
    origin_test_dir = origin_dir / "Test File" / "Test File"
    if moved_marker.exists():
        train_dir = origin_train_dir
        test_dir = origin_test_dir
    else:
        for src in [train_dir, test_dir]:
            dst = origin_dir / src.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(src), str(dst))

        train_dir = origin_train_dir
        test_dir = origin_test_dir
        moved_marker.write_text("ok\n", encoding="utf-8")

    # 3) 准备 images 索引，解决图片名与 txt 名空格不一致问题
    def build_image_map(dir_path: Path) -> dict[str, Path]:
        exts = (".jpg", ".jpeg", ".png")
        img_map: dict[str, Path] = {}
        for ext in exts:
            for img in dir_path.glob(f"*{ext}"):
                img_map[norm_key_from_stem(img.stem)] = img
        return img_map

    train_img_map = build_image_map(train_dir)
    test_img_map = build_image_map(test_dir)

    # 4) 输出目录准备
    variant = "color"
    for cls in classes:
        base = out_main / cls / variant
        for d in ("images", "csv", "json", "sets"):
            (base / d).mkdir(parents=True, exist_ok=True)

    # labelmap
    write_labelmap(out_main / "labelmap.json", classes)

    # 5) 划分：test 固定，val 从 train 中切分
    random.seed(args.seed)
    train_txts = sorted(train_dir.glob("*.txt"))
    test_txts = sorted(test_dir.glob("*.txt"))
    random.shuffle(train_txts)
    n_val = int(round(len(train_txts) * args.val_ratio))
    n_val = max(0, min(len(train_txts), n_val))
    val_txts = train_txts[-n_val:] if n_val > 0 else []
    tr_txts = train_txts[:-n_val] if n_val > 0 else train_txts

    split_map = {"train": tr_txts, "val": val_txts, "test": test_txts}
    counts = {
        "train": len(split_map["train"]),
        "val": len(split_map["val"]),
        "test": len(split_map["test"]),
        "total": len(split_map["train"]) + len(split_map["val"]) + len(split_map["test"]),
    }

    # 6) 生成 COCO 合并文件与 per-image csv/json
    # combined coco 的 categories 不包含 background
    categories = [{"id": big_cat_id(i), "name": classes[i - 1], "supercategory": "fruit"} for i in range(1, len(classes) + 1)]

    coco = {
        s: {"info": {"description": f"{root.name} (standardized)", "version": "1.0"}, "images": [], "annotations": [], "categories": categories}
        for s in ("train", "val", "test")
    }

    image_id = 1000000000
    ann_id = 3000000000
    item_id = 7000000000

    per_class_sets: dict[str, dict[str, list[str]]] = {c: {"train": [], "val": [], "test": []} for c in classes}

    def process_one_txt(txt_path: Path, img_map: dict[str, Path], split: str):
        nonlocal image_id, ann_id, item_id

        fruit_cls = extract_fruit_from_txt_stem(txt_path.stem)
        if not fruit_cls or fruit_cls not in classes:
            return 0, 0

        img_path = img_map.get(norm_key_from_stem(txt_path.stem))
        if img_path is None or not img_path.exists():
            return 0, 0

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        # 文件重命名：uuid___original_filename
        u = str(uuid.uuid4())
        new_name = f"{u}___{img_path.name}"
        new_stem = Path(new_name).stem

        label_id = classes.index(fruit_cls) + 1
        cat_id = big_cat_id(label_id)

        # 复制图片到 fruit 类目录
        dst_img = out_main / fruit_cls / variant / "images" / new_name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        # 读取 YOLO txt
        lines = txt_path.read_text(encoding="utf-8").strip().splitlines()
        yolo_rows = []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) < 5:
                continue
            # parts[0] is class id (always 0), ignore
            _, xc, yc, bw, bh = parts[:5]
            yolo_rows.append((float(xc), float(yc), float(bw), float(bh)))

        # 如果 txt 内容为空，仍保留空标注图片（compatible）
        image_id_local = image_id
        image_id += 1

        # per-image CSV/JSON
        csv_path = out_main / fruit_cls / variant / "csv" / f"{new_stem}.csv"
        json_path = out_main / fruit_cls / variant / "json" / f"{new_stem}.json"

        # CSV
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["#item", "x", "y", "width", "height", "label"])
            # JSON 注释
            ann_list = []
            for (xc, yc, bw, bh) in yolo_rows:
                x, y, bw_px, bh_px = bbox_from_yolo_xywh(xc, yc, bw, bh, img_w, img_h)
                # CSV item
                wr.writerow([item_id, x, y, bw_px, bh_px, label_id])

                # JSON annotation
                ann_list.append(
                    {
                        "id": ann_id,
                        "image_id": image_id_local,
                        "category_id": cat_id,
                        "segmentation": [],
                        "area": float(bw_px * bh_px),
                        "bbox": [x, y, bw_px, bh_px],
                    }
                )
                ann_id += 1
                item_id += 1

        # per-image JSON
        payload = {
            "info": {
                "description": "data",
                "version": "1.0",
                "year": 2025,
                "contributor": "standardization",
                "source": "raw_yolo",
                "license": {
                    "name": "Creative Commons Attribution 4.0 International",
                    "url": "https://creativecommons.org/licenses/by/4.0/",
                },
            },
            "images": [
                {
                    "id": image_id_local,
                    "width": img_w,
                    "height": img_h,
                    "file_name": new_name,
                    "size": dst_img.stat().st_size,
                    "format": "JPG" if dst_img.suffix.lower() in (".jpg", ".jpeg") else "PNG",
                    "url": "",
                    "hash": "",
                    "status": "success",
                    "original_filename": img_path.name,
                }
            ],
            "annotations": ann_list,
            "categories": [{"id": cat_id, "name": fruit_cls, "supercategory": "fruit"}],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # combined coco
        coco[split]["images"].append({"id": image_id_local, "width": img_w, "height": img_h, "file_name": new_name})
        for a in ann_list:
            coco[split]["annotations"].append(
                {
                    "id": a["id"],
                    "image_id": image_id_local,
                    "category_id": a["category_id"],
                    "bbox": a["bbox"],
                    "area": a["area"],
                    "iscrowd": 0,
                }
            )

        per_class_sets[fruit_cls][split].append(new_name)
        return len(yolo_rows), 1

    # process train/val/test
    for split, txts in split_map.items():
        img_map = train_img_map if split in ("train", "val") else test_img_map
        for txt in txts:
            process_one_txt(txt, img_map, split)

    # 7) 写 sets 文件
    for cls in classes:
        sets_dir = out_main / cls / variant / "sets"
        for split in ("train", "val", "test"):
            files = list(dict.fromkeys(per_class_sets[cls][split]))
            (sets_dir / f"{split}.txt").write_text("\n".join(files) + ("\n" if files else ""), encoding="utf-8")
        # all.txt
        all_files = []
        for split in ("train", "val", "test"):
            all_files.extend(per_class_sets[cls][split])
        all_files = list(dict.fromkeys(all_files))
        (sets_dir / "all.txt").write_text("\n".join(all_files) + ("\n" if all_files else ""), encoding="utf-8")

    # 8) 写 combined coco
    for split in ("train", "val", "test"):
        (ann_dir / f"combined_instances_{split}.json").write_text(
            json.dumps(coco[split], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 这里 combined_color_instances 保持与 combined_instances 一致（结构兼容）
        (ann_dir / f"combined_color_instances_{split}.json").write_text(
            json.dumps(coco[split], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 9) README/LICENSE
    strawberry_license = Path("/home/yuhanlin/Database/local/database/Strawberry/LICENSE")
    if strawberry_license.exists():
        shutil.copy2(strawberry_license, root / "LICENSE")
    else:
        # fallback：写最简 CC BY 4.0 文本
        (root / "LICENSE").write_text(
            "Creative Commons Attribution 4.0 International\n",
            encoding="utf-8",
        )

    meta = {"year": "2025", "contributor": "standardization"}
    readme = build_readme(root, classes, counts, meta)
    (root / "README.md").write_text(readme, encoding="utf-8")

    print("Done. Standardized under:", out_main)
    print("Combined coco:", ann_dir)


if __name__ == "__main__":
    main()

