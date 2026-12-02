"""Publishes this repo to a Hugging Face Docker Space (needs `hf auth login` with a write token first).
Usage: python deploy/deploy_space.py [space_name]"""
import os, shutil, sys, tempfile
from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["app.py", "Dockerfile", "requirements.txt", ".dockerignore", ".env.example", "RTY-BRIEF.md"]
DIRS = ["harness", "static", "samples"]
HEADER = """---
title: ClassCut lecture editing agent
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Agent that edits class recordings into clean lectures and reels
---

"""


def main():
    api = HfApi()
    user = api.whoami()["name"]
    name = sys.argv[1] if len(sys.argv) > 1 else "classcut"
    repo = f"{user}/{name}"
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    tmp = tempfile.mkdtemp()
    for f in FILES:
        shutil.copy(os.path.join(ROOT, f), tmp)
    for d in DIRS:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(tmp, d), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with open(os.path.join(ROOT, "README.md")) as f:
        body = f.read()
    with open(os.path.join(tmp, "README.md"), "w") as f:
        f.write(HEADER + body)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=tmp, commit_message="Deploy ClassCut")
    print(f"https://huggingface.co/spaces/{repo}")
    print(f"https://{user.lower()}-{name}.hf.space")


if __name__ == "__main__":
    main()
