import os
import csv
import librosa
import numpy as np
import warnings

# ================= CONFIGURATION =================
# Point this to the folder where your scene subfolders are located
SCENES_ROOT_DIR = '/data/ghosh/root/Causality-research/Saved_scenes'
# =================================================

def extract_scene_loudness(scene_path):
    """
    Loads audio from a video file and calculates the average loudness in dB.
    """
    try:
        # Load audio (mono=True mixes down to single channel for loudness)
        # sr=None preserves original sampling rate, or use sr=22050 for speed
        y, sr = librosa.load(scene_path, sr=22050, mono=True)
        
        # Calculate RMS (Root Mean Square) energy frame-by-frame
        # frame_length and hop_length are standard defaults
        rms_frames = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)
        
        # Convert RMS amplitude to Decibels (dB)
        # ref=1.0 sets the 0 dB point at max amplitude 1.0
        db_frames = librosa.amplitude_to_db(rms_frames, ref=1.0)
        
        # Calculate the average loudness for the whole scene
        average_loudness = np.mean(db_frames)
        
        return round(average_loudness, 4)

    except Exception as e:
        # Handle cases where video has no audio stream
        print(f"      ⚠️  Could not extract audio from {os.path.basename(scene_path)}: {e}")
        return None

def process_video_folder(video_folder_path):
    folder_name = os.path.basename(video_folder_path)
    csv_filename = f"{folder_name}_loudness.csv"
    csv_path = os.path.join(video_folder_path, csv_filename)
    
    scene_files = sorted([f for f in os.listdir(video_folder_path) if f.startswith('scene_') and f.endswith('.mp4')])
    
    if not scene_files:
        return

    print(f"📊 Analyzing Loudness for: {folder_name}")
    
    csv_data = []

    for scene_file in scene_files:
        full_path = os.path.join(video_folder_path, scene_file)
        
        # Extract feature
        loudness = extract_scene_loudness(full_path)
        
        if loudness is not None:
            # Append in format: [Filename, Loudness_Value]
            csv_data.append([scene_file, loudness])
    
    # Save to CSV
    if csv_data:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Writing Header
            writer.writerow(["Scene Filename", "Average Loudness (dB)"])
            # Writing Data
            writer.writerows(csv_data)
        
        print(f"   ✅ Saved: {csv_filename}")

def main():
    if not os.path.exists(SCENES_ROOT_DIR):
        print(f"Directory '{SCENES_ROOT_DIR}' not found.")
        return

    # Suppress librosa warnings (like 'mp3' headers in mp4 containers)
    warnings.filterwarnings("ignore")

    # Iterate over every folder in the root directory
    subfolders = [f.path for f in os.scandir(SCENES_ROOT_DIR) if f.is_dir()]
    
    print(f"Found {len(subfolders)} folders to process.\n")

    for folder in subfolders:
        process_video_folder(folder)

if __name__ == "__main__":
    main()