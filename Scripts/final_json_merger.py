import os
import glob
import pandas as pd
import json
import warnings

warnings.filterwarnings("ignore")

# =========================================================================
# ⚙️ CONFIGURATION
# =========================================================================
ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes-2"

# =========================================================================
# 🛠️ HELPER FUNCTIONS
# =========================================================================
def get_delimiter(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            header = f.readline()
            if '|' in header: return '|'
    except: pass
    return ','

def load_csv_features(file_path):
    data_map = {}
    sep = get_delimiter(file_path)
    try:
        df = pd.read_csv(file_path, sep=sep, engine='python')
        df.columns = [str(c).strip() for c in df.columns]
        
        key_col = None
        candidates = ['Scenes', 'Scene Filename', 'Filename']
        for cand in candidates:
            if cand in df.columns:
                key_col = cand
                break
        if not key_col:
            for c in df.columns:
                if 'scene' in c.lower() and 'number' not in c.lower():
                    key_col = c
                    break
        
        if key_col:
            for _, row in df.iterrows():
                raw_key = str(row[key_col])
                clean_key = raw_key.replace('.mp4', '').strip()
                features = {}
                for col in df.columns:
                    if col == key_col: continue
                    val = row[col]
                    if pd.isna(val): val = "N/A"
                    features[col] = str(val).strip()
                data_map[clean_key] = features
    except Exception as e:
        print(f"  ⚠️ Warning: Could not parse {os.path.basename(file_path)}: {e}")
    return data_map

# =========================================================================
# 🚀 MAIN MERGING LOGIC
# =========================================================================
def main():
    if not os.path.exists(ROOT_DIRECTORY):
        print(f"❌ Error: Root directory {ROOT_DIRECTORY} not found.")
        return

    subdirs = [f.path for f in os.scandir(ROOT_DIRECTORY) if f.is_dir()]
    print(f"📂 Scanning {len(subdirs)} folders...\n")
    
    success_count = 0
    skipped_count = 0

    for video_path in subdirs:
        video_id = os.path.basename(video_path)
        if video_id.startswith('.') or "temp" in video_id.lower(): continue
        
        # --- STRICT CHECK: Video must have actions.csv to be considered valid ---
        actions_csv = os.path.join(video_path, f"{video_id}_actions.csv")
        if not os.path.exists(actions_csv):
            # If the user previously generated a 'bad' JSON here, delete it to clean up
            bad_json = os.path.join(video_path, f"{video_id}_final_features.json")
            if os.path.exists(bad_json):
                os.remove(bad_json)
            
            skipped_count += 1
            continue

        # 1. Initialize with Timestamp
        scenes_csv = os.path.join(video_path, f"{video_id}_scenes.csv")
        merged_data = {}
        
        if os.path.exists(scenes_csv):
            try:
                df_scenes = pd.read_csv(scenes_csv, sep=',') 
                for _, row in df_scenes.iterrows():
                    fname = str(row.get('Filename', '')).replace('.mp4', '').strip()
                    if not fname: continue
                    start = str(row.get('Start Time', '00:00:00'))
                    end = str(row.get('End Time', '00:00:00'))
                    merged_data[fname] = {"Timestamp": f"{start} - {end}"}
            except: pass
        else:
            continue

        # 2. Process ALL other CSVs
        csv_files = glob.glob(os.path.join(video_path, "*.csv"))
        for csv_file in csv_files:
            fname = os.path.basename(csv_file)
            if fname.endswith("_scenes.csv"): continue
            
            feature_map = load_csv_features(csv_file)
            for scene_key, new_feats in feature_map.items():
                if scene_key not in merged_data:
                    merged_data[scene_key] = {"Timestamp": "Unknown"}
                merged_data[scene_key].update(new_feats)

        # 3. Save Final JSON
        sorted_keys = sorted(merged_data.keys())
        sorted_scenes = {k: merged_data[k] for k in sorted_keys}

        final_json = {
            "Video_id": video_id,
            "Scenes": sorted_scenes
        }
        
        output_path = os.path.join(video_path, f"{video_id}_final_features.json")
        with open(output_path, 'w') as f:
            json.dump(final_json, f, indent=4)
            
        success_count += 1

    print("-" * 40)
    print(f"✅ Successfully Merged: {success_count}")
    print(f"❌ Skipped (Incomplete): {skipped_count}")
    print("-" * 40)

if __name__ == "__main__":
    main()