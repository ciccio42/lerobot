"""Download lerobot/pi0_base (HF hub cache) and HuggingFaceVLA/libero (local dir) for the lerobot pi0 LIBERO fine-tune."""
import os
from huggingface_hub import snapshot_download
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
CACHE = "/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder/hub"
DS = "/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/open_x_embodiment/datasets/libero_hfvla_lerobot"
# print("pi0_base ->", snapshot_download("lerobot/pi0_base", cache_dir=CACHE, max_workers=8), flush=True)
# local_dir= hangs on beegfs (file lock in <local_dir>/.cache stuck in D state, 2026-11-23); the hub cache works.
snap = snapshot_download("HuggingFaceVLA/libero", repo_type="dataset", cache_dir=CACHE, max_workers=8)
if os.path.islink(DS) or not os.path.exists(DS):
    if os.path.islink(DS): os.remove(DS)
    os.symlink(snap, DS)
print("libero ->", snap, "(symlink", DS, ")", flush=True)
print("DOWNLOAD DONE", flush=True)
