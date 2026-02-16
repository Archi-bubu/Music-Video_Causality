import os
import glob
import pandas as pd
from BeatNet.BeatNet import BeatNet
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def initialize_beatnet():
    """
    Initialize BeatNet in offline mode.
    Mode 1 uses the particle filtering for online, but 'offline' with DBN 
    is standard for processing pre-recorded files.
    """
    return BeatNet(
        1, 
        mode='offline', 
        inference_model='DBN', 
        plot=[], 
        thread=False
    )

def process_video_folders(root_folder):
    # Initialize the estimator once
    estimator = initialize_beatnet()
    
    # Walk through the root directory
    for subdir, dirs, files in os.walk(root_folder):
        # filtering to find folders that actually contain mp4 scene files
        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        
        if not mp4_files:
            continue

        print(f"Processing folder: {subdir}")
        
        # Sort files to ensure scene_001 comes before scene_002
        mp4_files.sort()
        
        csv_data = []

        for file_path in mp4_files:
            file_name = os.path.basename(file_path)
            # Remove extension for the CSV entry (e.g., 'scene_001')
            scene_name = os.path.splitext(file_name)[0]
            
            try:
                # BeatNet process returns a numpy array: [[timestamp, beat_type], ...]
                # We extract the timestamps (column 0)
                output = estimator.process(file_path)
                
                if output is not None and len(output) > 0:
                    # Extract just the time column (beat timestamps)
                    beat_times = output[:, 0]
                    # Convert to a comma-separated string for the CSV
                    beat_value_str = ", ".join([f"{t:.3f}" for t in beat_times])
                else:
                    beat_value_str = "No beats detected"
                
            except Exception as e:
                print(f"Error processing {file_name}: {e}")
                beat_value_str = "Error"

            csv_data.append({'Scenes': scene_name, 'Beat_value': beat_value_str})

        # Save to CSV inside the current subfolder
        if csv_data:
            df = pd.DataFrame(csv_data)
            output_csv_path = os.path.join(subdir, "beats_data.csv")
            
            # Using pipe '|' separator as requested in your format example
            df.to_csv(output_csv_path, sep='|', index=False)
            print(f"Saved beats to: {output_csv_path}")

if __name__ == "__main__":
    # REPLACE 'dataset_root' with the actual path to your main folder containing the video subfolders
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"
    
    if os.path.exists(ROOT_DIRECTORY):
        process_video_folders(ROOT_DIRECTORY)
    else:
        print("The specified root directory does not exist.")