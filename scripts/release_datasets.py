#!/usr/bin/env python3
"""Upload the two dataset releases built by scripts/build_release_datasets.py.

  <owner>/tiny-aya-multilingual-safety-eval   public, un-gated (no attack text)
  <owner>/tiny-aya-multilingual-jailbreaks    gated with automatic approval: created PRIVATE, filled, gated, and only
                                              then made visible, so the attack text is never public without the gate
  python scripts/release_datasets.py          # dry run
  python scripts/release_datasets.py --yes
The token comes from the Hugging Face login and is never printed.
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "release"
SETS = [("tiny-aya-multilingual-safety-eval", R / "datasets" / "public", R / "dataset_card_public.md", False),
        ("tiny-aya-multilingual-jailbreaks", R / "datasets" / "gated", R / "dataset_card_gated.md", True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=get_token())
    owner = api.whoami()["name"]
    for name, folder, card, gated in SETS:
        files = [p for p in folder.rglob("*") if p.is_file()]
        repo = f"{owner}/{name}"
        print(f"{repo}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, "
              f"{'gated (auto-approve)' if gated else 'public'}")
        if not a.yes:
            continue
        shutil.copy(card, folder / "README.md")
        api.create_repo(repo, repo_type="dataset", private=gated, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), repo_type="dataset",
                          ignore_patterns=[".DS_Store"], commit_message="Release")
        if gated:
            api.update_repo_settings(repo, gated="auto", repo_type="dataset")
            info = api.dataset_info(repo)
            if info.gated != "auto":
                raise SystemExit(f"{repo}: gating not applied ({info.gated}); left private")
            api.update_repo_settings(repo, private=False, repo_type="dataset")
        info = api.dataset_info(repo)
        print(f"  https://huggingface.co/datasets/{repo}  private={info.private} gated={info.gated}")
    if not a.yes:
        print("dry run only; add --yes to upload")


if __name__ == "__main__":
    main()
