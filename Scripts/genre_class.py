import os
import csv
import json
import numpy as np
from essentia.standard import MonoLoader, TensorflowPredictEffnetDiscogs, TensorflowPredict2D

# ================= CONFIGURATION =================
SCENES_ROOT_DIR = '/data/ghosh/root/Causality-research/Saved_scenes'

# PATHS TO YOUR DOWNLOADED ESSENTIA MODELS
# Please ensure these paths are correct!
#MODEL_DIR = '/data/ghosh/root/models'  # <--- CHANGE THIS to where you keep .pb files
EMBEDDING_MODEL_PATH = os.path.join("/root/research/discogs-effnet-bs64-1.pb")
GENRE_MODEL_PATH = os.path.join("/root/research/mtg_jamendo_genre-discogs-effnet-1.pb")
METADATA_JSON_PATH = os.path.join("/root/research/mtg_jamendo_genre-discogs-effnet-1.json")
# =================================================

def load_genre_labels(json_path):
    """Loads the list of 87 genre classes from the JSON metadata."""
    if not os.path.exists(json_path):
        print(f"❌ Metadata file not found at {json_path}. Output will be class indices.")
        return None
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        # The JSON usually has a 'classes' field
        return data.get('classes', [])

def get_scene_genre(audio_path, loader, embedding_model, genre_model, classes):
    """
    Extracts audio, runs the model, and returns the top predicted genre.
    """
    try:
        # 1. Load Audio (16kHz is required for these specific models)
        loader.configure(filename=audio_path, sampleRate=16000, resampleQuality=4)
        audio = loader()

        # 2. Extract Embeddings
        embeddings = embedding_model(audio)

        # 3. Predict Genres
        # Output shape is typically (time_frames, 87_classes)
        predictions = genre_model(embeddings)

        # 4. Aggregate: Average probabilities across time (Scene-level)
        avg_predictions = np.mean(predictions, axis=0)

        # 5. Get Top-1 Class
        top_index = np.argmax(avg_predictions)
        
        if classes:
            return classes[top_index] # Return label (e.g., "Rock")
        else:
            return str(top_index) # Return index if no JSON found

    except Exception as e:
        print(f"      ⚠️  Error processing {os.path.basename(audio_path)}: {e}")
        return None

def process_video_folder(video_folder_path, loader, embed_model, genre_model, classes):
    folder_name = os.path.basename(video_folder_path)
    csv_filename = f"{folder_name}_genre.csv"
    csv_path = os.path.join(video_folder_path, csv_filename)
    
    scene_files = sorted([f for f in os.listdir(video_folder_path) if f.startswith('scene_') and f.endswith('.mp4')])
    
    if not scene_files:
        return

    print(f"🎸 Analyzing Genre for: {folder_name}")
    
    csv_data = []

    for scene_file in scene_files:
        full_path = os.path.join(video_folder_path, scene_file)
        
        # Get Genre
        genre = get_scene_genre(full_path, loader, embed_model, genre_model, classes)
        
        if genre:
            csv_data.append([scene_file, genre])
    
    # Save to CSV
    if csv_data:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Scene Filename", "Predicted Genre"])
            writer.writerows(csv_data)
        print(f"   ✅ Saved: {csv_filename}")

def main():
    if not os.path.exists(SCENES_ROOT_DIR):
        print(f"Directory '{SCENES_ROOT_DIR}' not found.")
        return

    # 1. Load Resources ONCE (Global) to save time
    print("⏳ Loading Essentia Models... (this takes a moment)")
    
    try:
        # Initialize Loader
        loader = MonoLoader()
        
        # Initialize Models
        # Note: 'PartitionedCall:1' is the specific output node for the discogs-effnet model
        embedding_model = TensorflowPredictEffnetDiscogs(
            graphFilename=EMBEDDING_MODEL_PATH, 
            output="PartitionedCall:1"
        )
        
        genre_model = TensorflowPredict2D(
            graphFilename=GENRE_MODEL_PATH
        )
        
        # Load Labels
        classes = load_genre_labels(METADATA_JSON_PATH)
        
        print("✅ Models loaded successfully.\n")

    except Exception as e:
        print(f"\n❌ CRITICAL ERROR LOADING MODELS: {e}")
        print("Please check paths to .pb files in the CONFIG section.")
        return

    # 2. Iterate Folders
    subfolders = [f.path for f in os.scandir(SCENES_ROOT_DIR) if f.is_dir()]
    print(f"Found {len(subfolders)} folders to process.\n")

    for folder in subfolders:
        process_video_folder(folder, loader, embedding_model, genre_model, classes)

if __name__ == "__main__":
    main()