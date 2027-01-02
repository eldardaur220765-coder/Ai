import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "data" / "download_dialogues.py"


class DialogueImportTests(unittest.TestCase):
    def test_local_csv_filters_duplicates_and_non_russian_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            source = temp / "input.csv"
            output = temp / "dialogues.jsonl"

            with source.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["q", "a"])
                writer.writeheader()
                writer.writerow({"q": "Привет, как дела?", "a": "Привет! Всё хорошо."})
                writer.writerow({"q": "Привет, как дела?", "a": "Привет! Всё хорошо."})
                writer.writerow({"q": "Расскажи о зиме.", "a": "Зимой часто идёт снег."})
                writer.writerow({"q": "What is this?", "a": "This is English only."})

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--csv", str(source),
                    "--output", str(output),
                    "--max-dialogues", "10",
                    "--min-dialogues", "2",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)

            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 2)
            self.assertTrue(all(record["synthetic"] for record in records))
            self.assertTrue(all(record["license"] == "CC0-1.0" for record in records))
            self.assertEqual(records[0]["messages"][0]["role"], "user")
            self.assertEqual(records[0]["messages"][1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
