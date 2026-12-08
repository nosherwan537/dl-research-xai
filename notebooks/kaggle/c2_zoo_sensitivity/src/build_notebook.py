"""Build c2_zoo_sensitivity.ipynb from the cell-marked source c2_zoo_sensitivity.py (`# %%` code cells, `# %% [markdown]` cells).

Usage (repo root): .venv/bin/python notebooks/kaggle/c2_zoo_sensitivity/src/build_notebook.py
Edit the .py source, then rebuild; the .ipynb is what Kaggle runs.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE / "c2_zoo_sensitivity.py", HERE.parent / "c2_zoo_sensitivity.ipynb"


def build():
    text = SRC.read_text()
    cells = []
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        is_md = "[markdown]" in header
        body = body.strip("\n")
        if is_md:
            body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        lines = [l + "\n" for l in body.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if is_md else "code", "id": f"c2-{len(cells):02d}", "metadata": {}, "source": lines}
        if not is_md:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    DST.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {DST} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
