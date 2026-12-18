"""CPU smoke validation tests for generated Colab notebooks."""

import ast
import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


class TestNotebooks(unittest.TestCase):
    def test_notebooks_valid_nbformat_and_python_syntax(self) -> None:
        expected = ("01_pilot_t4.ipynb", "02_train_and_eval.ipynb", "03_skd24_b25_dev.ipynb", "04_l4_600.ipynb")
        for name in expected:
            nb_path = NOTEBOOKS_DIR / name
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            cells = nb.get("cells", [])
            self.assertGreaterEqual(len(cells), 6)

            full_source = "\n".join("".join(c.get("source", [])) for c in cells)
            self.assertIn("/content/drive/MyDrive/BGE-M3", full_source)
            self.assertIn("897baa67c0ffddbfccf4e6776ff55310d67809d4", full_source)

            for idx, cell in enumerate(cells):
                if cell.get("cell_type") != "code":
                    continue
                src = "".join(cell.get("source", []))
                cleaned = "\n".join(
                    ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
                )
                ast.parse(cleaned, filename=f"{name}:cell_{idx}")


if __name__ == "__main__":
    unittest.main()
