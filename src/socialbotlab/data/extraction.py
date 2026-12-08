
"""Stream TwiBot-22 user profiles into a feature CSV."""

import csv
import os
import tempfile
from pathlib import Path

import ijson


PROFILE_COLUMNS = (
    "id",
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count",
)


def extract_profile_features(user: dict) -> dict:
    """Extract the four numerical profile features from a user."""

    if not isinstance(user, dict):
        raise ValueError("Each user must be a JSON object.")

    user_id = user.get("id")

    if user_id is None or str(user_id).strip() == "":
        raise ValueError("User ID is missing.")

    metrics = user.get("public_metrics")

    if metrics is None:
        metrics = {}

    if not isinstance(metrics, dict):
        raise ValueError("public_metrics must be an object or null.")

    return {
        "id": str(user_id),
        **{
            column: metrics.get(column)
            for column in PROFILE_COLUMNS[1:]
        },
    }


def extract_profiles(
    input_path: str | Path,
    output_path: str | Path,
) -> int:
    """
    Stream a JSON array of users into a profile feature CSV.

    Writes to a temporary file before replacing the output.
    Returns the number of extracted users.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must differ.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )

    temporary_path = Path(temporary_name)
    count = 0

    try:
        with (
            os.fdopen(fd, "w", newline="", encoding="utf-8") as target,
            input_path.open("rb") as source,
        ):
            writer = csv.DictWriter(
                target,
                fieldnames=PROFILE_COLUMNS,
            )
            writer.writeheader()

            for user in ijson.items(source, "item"):
                writer.writerow(extract_profile_features(user))
                count += 1

        if count == 0:
            raise ValueError("No users found in the JSON array.")

        os.replace(temporary_path, output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return count
