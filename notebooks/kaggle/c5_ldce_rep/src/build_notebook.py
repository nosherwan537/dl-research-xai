"""Build c5_ldce_rep.ipynb from c5_ldce_rep.py (`# %%` code cells, `# %% [markdown]` cells).

Usage (repo root): .venv/bin/python notebooks/kaggle/c5_ldce_rep/src/build_notebook.py
The source was generated from C4's c4_ldce_time.py (sections 1-4 + generators) plus the re-run test cells.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE / "c5_ldce_rep.py", HERE.parent / "c5_ldce_rep.ipynb"


def build(dst=DST):
    cells = []
    for block in re.split(r"^# %%", SRC.read_text(), flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        is_md = "[markdown]" in header
        body = body.strip("\n")
        if is_md:
            body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        lines = [l + "\n" for l in body.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if is_md else "code", "id": f"c5r-{len(cells):02d}", "metadata": {}, "source": lines}
        if not is_md:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    dst.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {dst} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
