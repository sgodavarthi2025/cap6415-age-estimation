"""Generate the final Kaggle CSV from both official CAP6415 archives."""
import argparse
import csv
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from build_submission import read_csv


def jpeg_members(archive):
    images = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.suffix.lower() != ".jpg":
            continue
        if path.name in images:
            raise ValueError(f"Repeated image filename: {path.name}")
        images[path.name] = member
    return images


def combine_archives(original, released, merged):
    with ZipFile(original) as course, ZipFile(released) as final:
        training = read_csv(course, "training.csv", ["Image", "Age"])
        testing = read_csv(course, "test.csv", ["Image"])
        train_names = [row["Image"] for row in training]
        test_names = [row["Image"] for row in testing]
        course_members = jpeg_members(course)
        final_members = jpeg_members(final)
        missing_training = set(train_names) - course_members.keys()
        missing_testing = set(test_names) - course_members.keys() - final_members.keys()
        if len(test_names) != 96 or missing_training or missing_testing:
            raise ValueError(
                f"Expected 96 test rows; found {len(test_names)} rows, "
                f"{len(missing_training)} missing training images, "
                f"{len(missing_testing)} missing test images."
            )
        if set(train_names).intersection(test_names):
            raise ValueError("Training and test identifiers overlap.")
        with ZipFile(merged, "w", compression=ZIP_STORED) as output:
            for filename in ("training.csv", "test.csv"):
                output.writestr(filename, course.read(filename))
            for name in train_names + test_names:
                if name in course_members:
                    member = course_members[name]
                    content = course.read(member)
                    if name in final_members and content != final.read(final_members[name]):
                        raise ValueError(f"Input archives disagree on image {name}")
                else:
                    member = final_members[name]
                    content = final.read(member)
                output.writestr(member, content)
    return test_names


def verify_csv(path, expected_names):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["Image", "Age"]:
            raise ValueError("Output must have exactly the Image and Age columns.")
        rows = list(reader)
    if [row["Image"] for row in rows] != expected_names:
        raise ValueError("Output filenames differ from test.csv.")
    if not all(math.isfinite(float(row["Age"])) for row in rows):
        raise ValueError("Output contains a non-finite age.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_zip", type=Path)
    parser.add_argument("released_test_zip", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("submission_final.csv"))
    parser.add_argument("--model-root", type=Path, help="Optional local pretrained model directory")
    parser.add_argument("--cache", type=Path, help="Optional feature cache directory")
    args = parser.parse_args()
    if args.output.resolve() in {args.original_zip.resolve(), args.released_test_zip.resolve()}:
        parser.error("Output must differ from the input archives.")
    if args.output.suffix.lower() != ".csv":
        parser.error("Output must have a .csv extension.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("build_submission_v3.py")
    with TemporaryDirectory(dir=args.output.resolve().parent, prefix=".cap6415-") as temp:
        merged = Path(temp) / "combined.zip"
        candidate = Path(temp) / "predictions.csv"
        test_names = combine_archives(args.original_zip, args.released_test_zip, merged)
        print("Verified both archives contain all 96 requested images together.", flush=True)
        command = [sys.executable, str(script), str(merged), str(candidate)]
        if args.model_root:
            command.extend(("--model-root", str(args.model_root)))
        if args.cache:
            command.extend(("--cache", str(args.cache)))
        subprocess.run(command, check=True)
        verify_csv(candidate, test_names)
        candidate.replace(args.output)
    print(f"Verified 96 predictions. Upload {args.output.resolve()} to Kaggle.")


if __name__ == "__main__":
    main()
