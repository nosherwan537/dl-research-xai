"""Build c5_removal.ipynb from the cell-marked source c5_removal.py (`# %%` code cells, `# %% [markdown]` cells).

Usage (repo root): .venv/bin/python notebooks/kaggle/c5_removal/src/build_notebook.py
Edit the .py source, then rebuild; the .ipynb is what Kaggle runs.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE / "c5_removal.py", HERE.parent / "c5_removal.ipynb"


def build(dst=DST, preset=None):
    text = SRC.read_text()
    if preset:   # e.g. {"METRICS_ONLY": "1"}: injected before RUN_MODE is read
        inj = "".join(f'os.environ.setdefault("{k}", "{v}")\n' for k, v in preset.items())
        text = text.replace('RUN_MODE = os.environ.get("RUN_MODE", "kaggle")', inj + 'RUN_MODE = os.environ.get("RUN_MODE", "kaggle")', 1)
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
        cell = {"cell_type": "markdown" if is_md else "code", "id": f"c5rm-{len(cells):02d}", "metadata": {}, "source": lines}
        if not is_md:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    dst.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {dst} ({len(cells)} cells)")


if __name__ == "__main__":
    import sys
    pre = {"KERNEL_BUDGET_S": sys.argv[sys.argv.index("--budget") + 1]} if "--budget" in sys.argv else None
    build(preset=pre)          # --budget <seconds>: end cleanly (and save) before a short GPU quota runs out
    if "--metrics-only" in sys.argv:   # recovery kernel: notebooks/kaggle/c5_removal/metrics_kernel/
        build(HERE.parent / "metrics_kernel" / "c5_removal_metrics.ipynb", {"METRICS_ONLY": "1"})
