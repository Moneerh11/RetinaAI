from PIL import Image
from src.data_loader import check_image


def test_valid_image(tmp_path):
    image_path = tmp_path / "valid.jpg"
    Image.new("RGB", (100, 100)).save(image_path)

    assert check_image(image_path) is True


def test_missing_image(tmp_path):
    image_path = tmp_path / "missing.jpg"

    assert check_image(image_path) is False


def test_corrupted_image(tmp_path):
    image_path = tmp_path / "corrupted.jpg"
    image_path.write_text("Not a real image")

    assert check_image(image_path) is False

import pandas as pd
from src.data_loader import validate_data


def test_validate_data(tmp_path):
    df = pd.DataFrame({
        "image_id": ["img1", "img1", "img2"],
        "classe": [0, 0, 9],
        "image_path": [
            str(tmp_path / "img1.jpg"),
            str(tmp_path / "img1.jpg"),
            str(tmp_path / "img2.jpg")
        ]
    })

    report = validate_data(df)

    assert report["total_records"] == 3
    assert report["duplicate_ids"] == 1
    assert report["invalid_labels"] == 1
    assert report["missing_images"] == 3

from src.data_loader import clean_data


def test_clean_data(tmp_path):
    valid_path = tmp_path / "valid.jpg"
    Image.new("RGB", (100, 100)).save(valid_path)

    df = pd.DataFrame({
        "image_id": ["img1", "img1", "img2", "img3"],
        "classe": [0, 0, 9, 2],
        "image_path": [
            str(valid_path),
            str(valid_path),
            str(valid_path),
            str(tmp_path / "missing.jpg")
        ]
    })

    cleaned = clean_data(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["image_id"] == "img1"
    assert len(df) == 4


from src import data_loader

def test_load_data(tmp_path, monkeypatch):
    metadata_path = tmp_path / "metadata.xlsx"

    sample = pd.DataFrame({
        "image_id": ["img1"],
        "classe": [0]
    })

    sample.to_excel(metadata_path, index=False)

    monkeypatch.setattr(
        data_loader, "METADATA_PATH", metadata_path
    )

    df = data_loader.load_data()

    assert len(df) == 1
    assert "image_path" in df.columns
    assert df.iloc[0]["image_id"] == "img1"    