"""Model folders: a local path as it is, or a Hugging Face repo id downloaded once into the Hugging Face cache."""
import os


def local_path(repo_or_path, revision=None):
    if os.path.isdir(os.path.expanduser(str(repo_or_path))):
        return os.path.expanduser(str(repo_or_path))
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=str(repo_or_path), revision=revision)
