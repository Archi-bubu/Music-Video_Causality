import os
import json
import time
import glob
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from tqdm import tqdm

# =========================================================================
# 🔴 PASTE YOUR API KEY HERE
# =========================================================================
API_KEY = "AIzaSyCOcF6Ab1CeoocSXVA1ZLlbHpTwWqpJD8M"

# =========================================================================
# ⚙️ CONFIGURATION
# =========================================================================
ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes-2"
# 327 scenes fits comfortably in chunks of 40
WINDOW_SIZE = 40  
OVERLAP = 10      

if API_KEY.startswith("PASTE"):
    print("❌ ERROR: Please paste your real API key in the script first!")
    exit(1)

genai.configure(api_key=API_KEY)

# =========================================================================
# 🤖 MODEL SETUP
# =========================================================================
def get_model():
    # Use Flash for speed (Flash 2.5 is excellent for this)
    return genai.GenerativeModel(
        'gemini-2.5-flash',
        generation_config=GenerationConfig(
            temperature=0.2,
            response_mime_type="application/json"
        )
    )

model = get_model()

# =========================================================================
# 📝 PROMPT
# =========================================================================
def create_chunk_prompt(video_id, scenes_chunk, chunk_index):
    scene_text = ""
    # We sort keys to ensure chronological order in the prompt
    sorted_keys = sorted(scenes_chunk.keys())
    
    for key in sorted_keys:
        scene_text += f"- {key}: {scenes_chunk[key]}\n"

    return f"""
    ### ROLE
    You are an expert Multimodal Video Analyst specializing in Causal Representation Learning.
    Your task is to identify logical CAUSAL CONNECTIONS between consecutive video scenes based on the provided feature data.

    ### INPUT CONTEXT
    Video ID: {video_id}
    Data Types:
    - Visuals: Actions, Objects, Visual Intensity, Motion.
    - Audio: Voice Presence, Beat Density, Loudness.
    - Music: Emotional Mood, Genre, Instruments, Key/Chords.

    ### YOUR TASK
    Analyze the chronological flow of scenes. Identify pairs (Scene N -> Scene N+1) where a clear causal or transitional logic exists.
    
    Focus on these 3 types of Causality:
    1. **Narrative Causality:** An action in Scene N physically leads to the situation in Scene N+1.
       *(e.g., "Gunshot" in Scene 1 -> "Person falling" in Scene 2)*
    2. **Emotional Causality:** The musical key or mood in Scene N creates an emotional buildup that resolves or explodes in Scene N+1.
       *(e.g., "Sad Minor Key" -> "Crying Action")*
    3. **Audio-Visual Synch:** A spike in audio features (Beats/Loudness) triggers a high-intensity visual change.
       *(e.g., "Drum Fill" -> "Fast Cut/High Motion")*

    ### STRICT OUTPUT FORMAT (STRICT JSON)
    Return a valid JSON list where every object has exactly these fields. # Do not include markdown formatting like ```json.
    1. "cause_scene": (string) ID of the first scene
    2. "effect_scene": (string) ID of the next scene
    3. "cause_factor": (string) The specific trigger (e.g. "Action: Punch")
    4. "effect_factor": (string) The specific result (e.g. "Mood: Aggressive")
    5. "confidence": (number) 0.0 to 1.0
    6. "reasoning": (string) Explanation of the link.
    
    Two examples of output are as given below. It should look like the following examples:
    [
      {{
        "cause_scene": "scene_001",
        "effect_scene": "scene_002",
        "cause_factor": "Action (Fighting)",
        "effect_factor": "Mood (Aggressive)",
        "confidence": 0.95,
        "reasoning": "The physical conflict in scene_001 immediately establishes the aggressive emotional tone found in scene_002."
      }},
      {{
        "cause_scene": "scene_005",
        "effect_scene": "scene_006",
        "cause_factor": "Instruments (Drums/Bass Spike)",
        "effect_factor": "Visual Intensity (High)",
        "confidence": 0.88,
        "reasoning": "The sudden introduction of heavy percussion causally triggers a spike in visual motion intensity."
      }}
    ]

    ### DATA TO ANALYZE
    {scene_text}

    """

def validate(data):
    req = ["cause_scene", "effect_scene", "cause_factor", "effect_factor", "confidence", "reasoning"]
    if not isinstance(data, list): return []
    return [i for i in data if all(k in i for k in req)]

# =========================================================================
# 🚀 MAIN LOOP (SLIDING WINDOW)
# =========================================================================
def main():
    print(f"\n🔍 Scanning for input JSONs (Window Size: {WINDOW_SIZE})...")
    json_files = glob.glob(os.path.join(ROOT_DIRECTORY, "*", "*_final_features.json"))
    print(f"📂 Found {len(json_files)} videos. Starting Sliding Window Analysis.\n")

    for json_path in tqdm(json_files):
        video_folder = os.path.dirname(json_path)
        video_id = os.path.basename(json_path).replace("_final_features.json", "")
        output_file = os.path.join(video_folder, f"{video_id}_causal.json")

        # 🔴 FORCE OVERWRITE (No "if exists" check)
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                all_scenes = data.get("Scenes", {})

            if not all_scenes: continue

            # -------------------------------------------------
            # ✂️ SLIDING WINDOW LOGIC
            # -------------------------------------------------
            sorted_keys = sorted(all_scenes.keys())
            full_video_causality = []
            
            # If video is smaller than window, process in one go
            if len(sorted_keys) <= WINDOW_SIZE:
                chunks = [(0, sorted_keys)]
            else:
                # Create overlapping chunks
                chunks = []
                for i in range(0, len(sorted_keys), WINDOW_SIZE - OVERLAP):
                    chunk_keys = sorted_keys[i : i + WINDOW_SIZE]
                    if len(chunk_keys) >= 2: # Need at least 2 scenes for causality
                        chunks.append((i, chunk_keys))

            # Process each chunk
            for i, keys in chunks:
                chunk_data = {k: all_scenes[k] for k in keys}
                
                try:
                    prompt = create_chunk_prompt(video_id, chunk_data, i)
                    response = model.generate_content(prompt)
                    
                    chunk_results = json.loads(response.text)
                    valid_results = validate(chunk_results)
                    full_video_causality.extend(valid_results)
                    
                    # Tiny sleep to prevent rate limits
                    time.sleep(0.5)
                    
                except Exception:
                    pass 

            # -------------------------------------------------
            # 💾 DEDUPLICATE & SAVE
            # -------------------------------------------------
            unique_causality = []
            seen_pairs = set()
            
            for item in full_video_causality:
                # Create a unique ID for the pair to filter duplicates from overlap
                pair_id = f"{item['cause_scene']}->{item['effect_scene']}"
                if pair_id not in seen_pairs:
                    unique_causality.append(item)
                    seen_pairs.add(pair_id)

            with open(output_file, 'w') as f:
                json.dump(unique_causality, f, indent=4)

        except Exception as e:
            # Save empty on failure so we don't break
            with open(output_file, 'w') as f:
                json.dump([], f)

    print("\n✅ Full Video Analysis Complete!")

if __name__ == "__main__":
    main()