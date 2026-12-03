from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEMO = DATA / "demo_images"

DEMO.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "balanced_metadata.csv")

original = df[
    df["is_augmented"].astype(str).str.lower() == "false"
]

for grade in range(5):
    rows = original[original["classe"] == grade]

    for _, row in rows.iterrows():
        before = ROOT / str(row["image_path"]).replace("\\", "/")
        after = ROOT / str(row["processed_image_path"]).replace("\\", "/")

        if before.is_file() and after.is_file():
            with Image.open(before) as img:
                img.convert("RGB").save(
                    DEMO / f"grade_{grade}_before.jpg"
                )

            with Image.open(after) as img:
                img.convert("RGB").save(
                    DEMO / f"grade_{grade}_after.jpg"
                )

            print(f"Grade {grade}: Images saved successfully")
            break
    else:
        print(f"Grade {grade}: No image pair found")

print("Done!")