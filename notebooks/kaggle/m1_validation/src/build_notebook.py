"""Build m1_validation.ipynb from the cell-marked source m1_validation.py (`# %%` code cells, `# %% [markdown]` cells).

Usage (repo root): python notebooks/kaggle/m1_validation/src/build_notebook.py
Edit the .py source, then rebuild; the .ipynb is what Kaggle runs.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE / "m1_validation.py", HERE.parent / "m1_validation.ipynb"

cells = []
for block in re.split(r"^# %%", SRC.read_text(encoding="utf-8"), flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    is_md = "[markdown]" in header
    body = body.strip("\n")
    if is_md:
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
    cell = {"cell_type": "markdown" if is_md else "code", "id": f"m1v-{len(cells):02d}", "metadata": {},
            "source": body.splitlines(keepends=True)}
    if not is_md:
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {DST} ({len(cells)} cells)")
