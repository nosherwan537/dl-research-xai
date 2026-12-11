"""Point a notebook folder's kernel-metadata.json at your own Kaggle account.

    python notebooks/kaggle/set_owner.py <folder> <kaggle-username>

Only the kernel "id" changes. dataset_sources keep their owner
(nosherwantahir/gapc-c*-run1), so those datasets must be shared with you.
Never add machine_shape.
"""
import json, pathlib, sys

folder, user = pathlib.Path(sys.argv[1]), sys.argv[2]
meta_path = folder / "kernel-metadata.json"
meta = json.loads(meta_path.read_text())
slug = meta["id"].split("/", 1)[1]
meta["id"] = f"{user}/{slug}"
meta.pop("machine_shape", None)
meta_path.write_text(json.dumps(meta, indent=2) + "\n")
print(f"{meta_path}: id -> {meta['id']}")
