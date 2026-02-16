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

if API_KEY.startswith("PASTE"):
    print("❌ ERROR: Please paste your real API key in the script first!")
    exit(1)

genai.configure(api_key=API_KEY)

# =========================================================================
# 🤖 MODEL SETUP (Gemini 2.5 Flash)
# =========================================================================
def get_model():
    full_config = GenerationConfig(
        temperature=0.2,               
        response_mime_type="application/json"  # 🔒 FORCES JSON OUTPUT
    )
    
    # Using the specific model version you requested
    return genai.GenerativeModel('gemini-2.5-flash', generation_config=full_config)

model = get_model()

# =========================================================================
# 📝 PROMPT (EXACTLY AS REQUESTED)
# =========================================================================
def create_strict_prompt(video_id, scenes_data):
    scene_text = ""
    # Limit to first 20 scenes to respect token limits
    sorted_keys = sorted(scenes_data.keys())[:20] 
    
    for key in sorted_keys:
        data = scenes_data[key]
        scene_text += f"- {key}: {data}\n"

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

# -------------------------------------------------------------------------
# 🔍 VALIDATOR
# -------------------------------------------------------------------------
def validate_output(data):
    required_keys = ["cause_scene", "effect_scene", "cause_factor", "effect_factor", "confidence", "reasoning"]
    if not isinstance(data, list): return []
    valid_items = []
    for item in data:
        if all(key in item for key in required_keys):
            valid_items.append(item)
    return valid_items

# =========================================================================
# 🚀 MAIN LOOP (FORCE OVERWRITE)
# =========================================================================
def main():
    print("\n🔍 Scanning for input JSONs...")
    json_files = glob.glob(os.path.join(ROOT_DIRECTORY, "*", "*_final_features.json"))
    print(f"📂 Found {len(json_files)} videos. REGENERATING ALL FILES (Force Overwrite).\n")

    for json_path in tqdm(json_files):
        video_folder = os.path.dirname(json_path)
        filename = os.path.basename(json_path)
        video_id = filename.replace("_final_features.json", "")
        
        output_file = os.path.join(video_folder, f"{video_id}_causal.json")

        # 🔴 NO "IF EXISTS" CHECK -> This forces the script to run for every file
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                scenes = data.get("Scenes", {})

            if not scenes: continue

            # Generate
            prompt = create_strict_prompt(video_id, scenes)
            response = model.generate_content(prompt)
            
            # Parse & Validate
            raw_data = json.loads(response.text)
            clean_data = validate_output(raw_data)
            
            # Save (Overwrites existing file)
            with open(output_file, 'w') as f:
                json.dump(clean_data, f, indent=4)

            time.sleep(1.0) 

        except Exception as e:
            # Save empty list on failure to keep pipeline clean
            with open(output_file, 'w') as f:
                json.dump([], f)
            pass

    print("\n✅ Strict Causal Generation Complete!")

if __name__ == "__main__":
    main()