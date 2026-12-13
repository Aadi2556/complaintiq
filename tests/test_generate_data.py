import csv

import pytest

from src.generate_data import DATASET_SIZE, build_complaints, generate_complaints


def test_build_complaints_returns_250_unique_unlabelled_cases():
    complaints = build_complaints()

    assert len(complaints) == DATASET_SIZE
    assert len({row["complaint_id"] for row in complaints}) == DATASET_SIZE
    assert len({row["complaint_text"] for row in complaints}) == DATASET_SIZE
    assert all(set(row) == {"complaint_id", "complaint_text"} for row in complaints)


def test_generate_complaints_writes_expected_csv(tmp_path):
    output_path = generate_complaints(tmp_path / "complaints.csv")

    with output_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert reader.fieldnames == ["complaint_id", "complaint_text"]
    assert len(rows) == DATASET_SIZE


def test_generate_complaints_does_not_overwrite_existing_file(tmp_path):
    output_path = tmp_path / "complaints.csv"
    output_path.write_text("keep this file\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        generate_complaints(output_path)

    assert output_path.read_text(encoding="utf-8") == "keep this file\n"
