"""One-time setup: create static/images symlink and generate+train."""
import os, sys
from pathlib import Path

BASE = Path(__file__).parent
# Re-create symlink so Flask serves charts
target = BASE / "static" / "images"
source = BASE / "images"
if not target.exists():
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source)
    print("[✓] static/images symlink created")

# On Windows symlinks need admin; fall back to copying
import sys
if sys.platform == "win32":
    import shutil
    if target.is_symlink(): target.unlink()
    if not target.exists():
        shutil.copytree(str(source), str(target))
    print("[✓] static/images copied (Windows)")

sys.path.insert(0, str(BASE / "src"))
from generate_data import generate
from train_model   import run as train
generate()
train()
print("\n✅  Setup complete. Now run:  python app.py")
