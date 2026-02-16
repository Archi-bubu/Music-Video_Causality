import os

root_path = "/data/ghosh/root/Causality-research/Saved_scenes-2/ggH2q8FVaks"

try:
    # List everything in the directory and filter for directories only
    folders = [f for f in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, f))]
    print(f"Immediate subfolders: {len(folders)}")
except FileNotFoundError:
    print("Folder not found.")