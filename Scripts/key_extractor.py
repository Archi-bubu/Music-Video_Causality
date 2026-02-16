import sys
import os
import glob
import pandas as pd
import warnings
import subprocess
import shutil
import re

# Suppress Warnings
warnings.filterwarnings("ignore")

def check_requirements():
    """Checks if ffmpeg and skey are installed."""
    if shutil.which("ffmpeg") is None:
        print("CRITICAL ERROR: 'ffmpeg' is not installed.")
        print("Please run: apt-get install -y ffmpeg")
        sys.exit(1)
    
    # Check if we can import skey (just as a sanity check)
    try:
        import skey
    except ImportError:
        print("CRITICAL ERROR: 'skey' python package is not installed.")
        print("Please go to the skey folder and run: pip install .")
        sys.exit(1)

def extract_audio(video_path):
    """
    Extracts audio from MP4 to a temporary WAV file using ffmpeg.
    Returns the path to the temporary wav file.
    """
    temp_audio_path = os.path.splitext(video_path)[0] + "_temp.wav"
    
    # FFmpeg: Extract audio to WAV (PCM 16-bit, 44.1kHz, Stereo)
    command = [
        "ffmpeg", 
        "-i", video_path, 
        "-vn",               # No video
        "-acodec", "pcm_s16le", 
        "-ar", "44100", 
        "-ac", "2", 
        temp_audio_path, 
        "-y"                 # Overwrite
    ]
    
    try:
        # Run ffmpeg silently
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return temp_audio_path
    except subprocess.CalledProcessError:
        return None

def get_key_prediction(audio_path):
    """
    Runs S-Key inference and parses the output to return ONLY the key.
    """
    try:
        # Run the command
        # Note: If you have a GPU, change 'cpu' to 'cuda' below
        result = subprocess.run(
            ["skey", audio_path, "--device", "cpu"],
            capture_output=True,
            text=True
        )
        
        # --- NEW PARSING LOGIC ---
        # The output looks like: "✅ Predicted key for .../file.wav: B Major"
        # We look for the colon at the end of the line
        
        # Combine stdout and stderr just in case
        full_output = result.stdout + result.stderr
        
        # Regex to find the key after the colon
        # It looks for "Predicted key for [filepath]: [The Key]"
        match = re.search(r"Predicted key for.*:\s*(.*)", full_output)
        
        if match:
            key = match.group(1).strip()
            # If the tool explicitly returns "error", we keep it or change it to "None"
            if key.lower() == "error":
                return "No_Key_Found"
            return key
        else:
            return "Parse_Error"

    except Exception as e:
        print(f"Inference Error: {e}")
        return "Exec_Error"

def process_key_extraction(root_folder):
    print("Starting S-Key Extraction...")
    
    for subdir, dirs, files in os.walk(root_folder):
        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        
        if not mp4_files:
            continue

        video_name = os.path.basename(subdir)
        print(f"Processing folder: {video_name}")

        mp4_files.sort()
        csv_data = []

        for file_path in mp4_files:
            file_name = os.path.basename(file_path)
            scene_name = os.path.splitext(file_name)[0]
            
            # 1. Convert to WAV
            temp_audio = extract_audio(file_path)
            
            key_value = "Audio_Fail"
            
            if temp_audio and os.path.exists(temp_audio):
                try:
                    # 2. Detect Key (and parse result cleanly)
                    key_value = get_key_prediction(temp_audio)
                finally:
                    # 3. Cleanup
                    if os.path.exists(temp_audio):
                        os.remove(temp_audio)

            csv_data.append({
                'Scenes': scene_name,
                'Key': key_value
            })

        # Save to CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            output_filename = f"{video_name}_key.csv"
            output_csv_path = os.path.join(subdir, output_filename)
            
            # Using pipe '|' separator
            df.to_csv(output_csv_path, sep='|', index=False)
            print(f"Saved key data to: {output_csv_path}")

if __name__ == "__main__":
    check_requirements()

    # UPDATE THIS PATH
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"

    if os.path.exists(ROOT_DIRECTORY):
        process_key_extraction(ROOT_DIRECTORY)
    else:
        print(f"The directory '{ROOT_DIRECTORY}' does not exist.")