import argparse
import glob
import os
import random
import shutil

CLASS_MAP = {
    "Cassava Bacterial Blight (CBB)": "Cassava___bacterial_blight",
    "Cassava Brown Streak Disease (CBSD)": "Cassava___brown_streak_disease",
    "Cassava Green Mottle (CGM)": "Cassava___green_mottle",
    "Cassava Healthy": "Cassava___healthy",
    "Cassava Mosaic Disease (CMD)": "Cassava___mosaic_disease",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="the Kaggle download, e.g. ~/Downloads/cassava-leaf-disease-classification")
    ap.add_argument("--dest", default="data/images/cassava")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.dest, exist_ok=True)
    for folder, target in CLASS_MAP.items():
        files = sorted(glob.glob(os.path.join(args.source, "train_images", folder, "*")))
        if not files:
            files = sorted(glob.glob(os.path.join(args.source, folder, "*")))
        if not files:
            print(f"skip {folder}: no images found")
            continue
        chosen = random.sample(files, min(args.per_class, len(files)))
        out = os.path.join(args.dest, target)
        os.makedirs(out, exist_ok=True)
        for f in chosen:
            shutil.copy2(f, os.path.join(out, os.path.basename(f)))
        print(f"{target}: {len(chosen)} images")

if __name__ == "__main__":
    main()
