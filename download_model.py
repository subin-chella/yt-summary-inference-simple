from huggingface_hub import snapshot_download
model_id="prakash-mani/youtube_summary_merged"
snapshot_download(repo_id=model_id, local_dir="youtube_summary_merged",
                  local_dir_use_symlinks=False, revision="main")