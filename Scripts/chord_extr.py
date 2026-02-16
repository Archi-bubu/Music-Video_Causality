import os
import glob
import pandas as pd
import shutil
import subprocess
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# CONFIGURATION
REPO_PATH = "/root/research/BTC-ISMIR19"  # Path to the cloned repo
MODEL_FILE = "btc_model.pt"               # Name of the weight file you downloaded
PYTHON_EXEC = "python"                    # Python executable to use

def extract_audio_for_folder(video_folder, temp_audio_dir):
    """
    Converts all mp4s in a video folder to wav files in a temp directory.
    Returns a list of created wav filenames.
    """
    if not os.path.exists(temp_audio_dir):
        os.makedirs(temp_audio_dir)

    mp4_files = glob.glob(os.path.join(video_folder, "*.mp4"))
    mp4_files.sort()
    
    created_files = []
    
    for file_path in mp4_files:
        file_name = os.path.basename(file_path)
        # Create temp wav name: scene_001.wav
        wav_name = os.path.splitext(file_name)[0] + ".wav"
        wav_path = os.path.join(temp_audio_dir, wav_name)
        
        # FFmpeg extraction
        cmd = [
            "ffmpeg", "-i", file_path, 
            "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", 
            wav_path, "-y"
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        created_files.append(wav_name)
        
    return created_files

def parse_lab_file(lab_path):
    """
    Reads a chord .lab file and returns a simplified string of chords.
    Example lab file:
      0.0 1.5 C:maj
      1.5 3.0 G:maj
    Returns: "C:maj, G:maj"
    """
    if not os.path.exists(lab_path):
        return "Inference_Failed"

    chords = []
    try:
        with open(lab_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    chord = parts[2]
                    # Filter out 'N' or 'No chord' if you prefer, or keep them
                    if chord not in chords: # Simple dedup preserving order
                        chords.append(chord)
    except Exception:
        return "Read_Error"

    return ", ".join(chords) if chords else "No_Chord_Detected"

def process_video_folders(root_directory):
    # Setup paths
    temp_audio_dir = os.path.join(root_directory, "temp_audio_processing")
    temp_result_dir = os.path.join(root_directory, "temp_chord_results")
    
    # Check if weight file exists
    weight_path = os.path.join(REPO_PATH, MODEL_FILE)
    if not os.path.exists(weight_path):
        print(f"CRITICAL WARNING: Model weight file not found at {weight_path}")
        print("Please download the pre-trained weights to the BTC-ISMIR19 folder.")
        # We continue, assuming the user might have set it up differently, 
        # but the subprocess call will likely fail if missing.

    for subdir, dirs, files in os.walk(root_directory):
        # Skip our own temp folders
        if "temp_" in subdir:
            continue

        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        if not mp4_files:
            continue
            
        video_name = os.path.basename(subdir)
        print(f"Processing folder: {video_name}")
        
        # 1. Prepare Audio
        extract_audio_for_folder(subdir, temp_audio_dir)
        
        # 2. Run BTC Inference (calling their test.py)
        # We run it on the ENTIRE temp folder at once for speed
        # Command: python test.py --audio_dir [input] --save_dir [output] --voca [False=MajMin]
        inference_cmd = [
            PYTHON_EXEC, os.path.join(REPO_PATH, "test.py"),
            "--audio_dir", temp_audio_dir,
            "--save_dir", temp_result_dir,
            "--voca", "False" # False = Maj/Min (25 classes), True = Large Vocab
        ]
        
        print("  Running BTC inference...")
        try:
            # We must run this inside the repo directory so it finds its utils/models
            subprocess.run(inference_cmd, cwd=REPO_PATH, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  Error running BTC: {e}")
            
        # 3. Collect Results
        csv_data = []
        mp4_files.sort()
        
        for file_path in mp4_files:
            scene_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # The tool creates .lab files with the same name as the wav
            lab_filename = scene_name + ".lab"
            lab_path = os.path.join(temp_result_dir, lab_filename)
            
            chord_value = parse_lab_file(lab_path)
            
            csv_data.append({
                'Scenes': scene_name,
                'Chord': chord_value
            })
            
        # 4. Save CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            output_csv_path = os.path.join(subdir, f"{video_name}_chord.csv")
            df.to_csv(output_csv_path, sep='|', index=False)
            print(f"  Saved chords to: {output_csv_path}")

        # 5. Cleanup for next batch
        if os.path.exists(temp_audio_dir):
            shutil.rmtree(temp_audio_dir)
        if os.path.exists(temp_result_dir):
            shutil.rmtree(temp_result_dir)

if __name__ == "__main__":
    # UPDATE THIS to your actual dataset location
    DATASET_ROOT = "/data/ghosh/root/Causality-research/Saved_scenes"
    
    if os.path.exists(DATASET_ROOT):
        process_video_folders(DATASET_ROOT)
    else:
        print("Dataset directory not found.")