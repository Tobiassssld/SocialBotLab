
import csv
import json

import pytest

from socialbotlab.data.extraction import extract_profiles
from socialbotlab.data.extraction import extract_profile_features

def test_extract_profiles_from_json(tmp_path):
    users = [
        {
            "id": "001",
            "public_metrics": {
                "followers_count": 100,
                "following_count": 50,
                "tweet_count": 20,
                "listed_count": 2,
            },
        },
        {
            "id": "002",
            "public_metrics": None,
        },
    ]

    input_path = tmp_path / "users.json"
    output_path = tmp_path / "profiles.csv"

    input_path.write_text(
        json.dumps(users),
        encoding="utf-8",
    )

    count = extract_profiles(input_path, output_path)

    with output_path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    assert count == 2
    assert len(records) == 2
    assert records[0]["id"] == "001"
    assert records[0]["followers_count"] == "100"
    assert records[1]["followers_count"] == ""


def test_invalid_user_preserves_existing_output(tmp_path):
    input_path = tmp_path / "users.json"
    output_path = tmp_path / "profiles.csv"

    input_path.write_text(
        json.dumps([{"public_metrics": {}}]),
        encoding="utf-8",
    )
    output_path.write_text("existing data", encoding="utf-8")

    with pytest.raises(ValueError, match="User ID"):
        extract_profiles(input_path, output_path)

    assert output_path.read_text(
        encoding="utf-8"
    ) == "existing data"


def test_empty_json_array_rejected(tmp_path):
    input_path = tmp_path / "users.json"
    output_path = tmp_path / "profiles.csv"

    input_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="No users"):
        extract_profiles(input_path, output_path)

    assert not output_path.exists()

def test_partial_profile_metrics():
    user = {
        "id": "u3",
        "public_metrics": {
            "followers_count": 30
        }
    }

    result = extract_profile_features(user)

    assert result["id"] == "u3"
    assert result["followers_count"] == 30
    assert result["following_count"] is None
    assert result["tweet_count"] is None
    assert result["listed_count"] is None