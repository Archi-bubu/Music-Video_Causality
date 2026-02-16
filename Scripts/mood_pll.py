import sys
import os
import shutil
import json
import torch
import warnings
import glob
import subprocess
import traceback
import math
import time  # <--- Added for timing
import numpy as np
import pandas as pd
import torchaudio
import torchaudio.transforms as T
import torch.multiprocessing as mp  # <--- Added for Parallelism
from pathlib import Path
from tqdm import tqdm

# --- PATCH START: Fix for PyTorch 2.6+ "Weights Only" Error ---
original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = safe_load

# =========================================================================
# 1. SMART CONFIGURATION & AUTO-LOCATE
# =========================================================================

ROOT_DIRECTORY = '/ghosh/root/Causality-research/Saved_scenes-2'
CSV_SEP = "|"

def find_library_root(search_path, marker_file="btc_model.py"):
    """
    Searches for the directory containing 'utils/btc_model.py'.
    Returns the parent directory (the Library Root).
    """
    # print(f"🔍 Searching for Music2Emotion library in: {search_path}...")
    for root, dirs, files in os.walk(search_path):
        if marker_file in files and os.path.basename(root) == "utils":
            library_root = os.path.dirname(root)
            # print(f"✅ Found library at: {library_root}")
            return library_root
    return None

# 1. Locate Library
LIBRARY_PATH = "/ghosh/Video2Music"
if not os.path.exists(os.path.join(LIBRARY_PATH, "utils", "btc_model.py")):
    print(f"⚠️ 'utils' folder not found in {LIBRARY_PATH}. Attempting auto-locate...")
    # Try common locations
    found_path = find_library_root("/ghosh") 
    if not found_path:
        found_path = find_library_root("/root/research")
    
    if found_path:
        LIBRARY_PATH = found_path
    else:
        print("❌ CRITICAL ERROR: Could not find 'Music2Emotion' files.")
        sys.exit(1)

# 2. Setup Environment
# print(f"📂 Switching working directory to: {LIBRARY_PATH}")
os.chdir(LIBRARY_PATH)
sys.path.insert(0, LIBRARY_PATH)
warnings.filterwarnings("ignore")

# 3. Import Library Modules
try:
    import mir_eval
    import pretty_midi as pm
    from music21 import converter
    from utils import logger
    from utils.btc_model import BTC_model
    from utils.mert import FeatureExtractorMERT
    from model.linear_mt_attn_ck import FeedforwardModelMTAttnCK
    from utils.mir_eval_modules import audio_file_to_features, idx2voca_chord
    from utils.hparams import HParams
    # print("✅ Library imports successful.")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("   Ensure dependencies: pip install mir_eval pretty_midi music21 librosa")
    sys.exit(1)

# =================================================
# 2. HELPER FUNCTIONS
# =================================================

PITCH_CLASS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
tonic_signatures = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
mode_signatures = ["major", "minor"]

pitch_num_dic = {
    'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
    'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
}
minor_major_dic2 = {
    'Db':'C#', 'Eb':'D#', 'Gb':'F#', 'Ab':'G#', 'Bb':'A#'
}
shift_major_dic = {
    'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
    'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
}
shift_minor_dic = {
    'A': 0, 'A#': 1, 'B': 2, 'C': 3, 'C#': 4, 'D': 5,  
    'D#': 6, 'E': 7, 'F': 8, 'F#': 9, 'G': 10, 'G#': 11, 
}

segment_duration = 30
resample_rate = 24000

def normalize_chord(file_path, key, key_type='major'):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    if key == "None":
        new_key = "C major"
        shift = 0
    else:
        if len(key) == 1:
            key = key[0].upper()
        else:
            key = key[0].upper() + key[1:]

        if key in minor_major_dic2:
            key = minor_major_dic2[key]
        
        shift = 0
        
        if key_type == "major":
            shift = shift_major_dic.get(key, 0)
        else:
            shift = shift_minor_dic.get(key, 0)
    
    converted_lines = []
    for line in lines:
        if line.strip():
            parts = line.split()
            start_time, end_time, chord = parts[0], parts[1], parts[2]
            
            if chord in ["N", "X"]:
                newchordnorm = chord
            elif ":" in chord:
                pitch, attr = chord.split(":")
                pnum = pitch_num_dic.get(pitch, 0)
                new_idx = (pnum - shift) % 12
                newchordnorm = f"{PITCH_CLASS[new_idx]}:{attr}"
            else:
                pnum = pitch_num_dic.get(chord, 0)
                new_idx = (pnum - shift) % 12
                newchordnorm = PITCH_CLASS[new_idx]
            
            converted_lines.append(f"{start_time} {end_time} {newchordnorm}\n")
    return converted_lines

def sanitize_key_signature(key):
    return key.replace('-', 'b')

def resample_waveform(waveform, original_sample_rate, target_sample_rate):
    if original_sample_rate != target_sample_rate:
        resampler = T.Resample(original_sample_rate, target_sample_rate)
        return resampler(waveform), target_sample_rate
    return waveform, original_sample_rate

def split_audio(waveform, sample_rate):
    segment_samples = segment_duration * sample_rate
    total_samples = waveform.size(0)
    segments = []
    for start in range(0, total_samples, segment_samples):
        end = start + segment_samples
        if end <= total_samples:
            segments.append(waveform[start:end])
    if len(segments) == 0:
        segments.append(waveform)
    return segments

def pad_to_30_seconds(waveform, sample_rate):
    target_len = 30 * sample_rate
    current_len = waveform.shape[-1]
    if current_len >= target_len:
        return waveform[:, :target_len]
    else:
        pad_len = target_len - current_len
        padding = torch.zeros((waveform.shape[0], pad_len))
        return torch.cat((waveform, padding), dim=1)

def safe_remove_dir(directory):
    directory = Path(directory)
    if directory.exists():
        try:
            shutil.rmtree(directory)
        except:
            pass

def extract_audio_ffmpeg(video_path, gpu_id):
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    # Unique temp name for each GPU process
    temp_wav = os.path.join(video_dir, f"{video_name}_temp_mood_gpu{gpu_id}.wav")
    
    command = [
        "ffmpeg", "-y", "-i", video_path, 
        "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", 
        temp_wav
    ]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        return temp_wav
    except subprocess.CalledProcessError as e:
        return None
    except Exception:
        return None

# =================================================
# 3. MAIN CLASS
# =================================================

class Music2emoBatch:
    def __init__(self, device):
        self.device = device  # Device passed from worker process
        
        # Paths
        model_weights = "saved_models/J_all.ckpt"
        
        # print(f"   [{self.device}] Initializing Models...")
        self.feature_extractor = FeatureExtractorMERT(model_name='m-a-p/MERT-v1-95M', device=self.device, sr=resample_rate)
        
        self.music2emo_model = FeedforwardModelMTAttnCK(
            input_size=768 * 2,
            output_size_classification=56,
            output_size_regression=2
        )

        # Load Weights
        checkpoint = torch.load(model_weights, map_location=self.device, weights_only=False)
        state_dict = {k.replace("model.", ""): v for k, v in checkpoint["state_dict"].items()}
        model_keys = set(self.music2emo_model.state_dict().keys())
        filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_keys}
        self.music2emo_model.load_state_dict(filtered_state_dict)
        self.music2emo_model.to(self.device)
        self.music2emo_model.eval()

        # Config & BTC Model
        self.config = HParams.load("./inference/data/run_config.yaml")
        self.config.feature['large_voca'] = True
        self.config.model['num_chords'] = 170
        
        self.idx_to_voca = idx2voca_chord()
        self.btc_model = BTC_model(config=self.config.model).to(self.device)

        btc_ckpt = './inference/data/btc_model_large_voca.pt'
        if os.path.isfile(btc_ckpt):
            ckpt = torch.load(btc_ckpt, map_location=self.device)
            self.mean = ckpt['mean']
            self.std = ckpt['std']
            self.btc_model.load_state_dict(ckpt['model'])

        # Mappings
        self.tonic_to_idx = {t: i for i, t in enumerate(tonic_signatures)}
        self.mode_to_idx = {m: i for i, m in enumerate(mode_signatures)}
        
        with open('inference/data/chord.json', 'r') as f: self.chord_to_idx = json.load(f)
        with open('inference/data/chord_root.json') as f: self.chordRootDic = json.load(f)
        with open('inference/data/chord_attr.json') as f: self.chordAttrDic = json.load(f)

    def predict_file(self, audio_path, gpu_id):
        # Temp Dirs unique to GPU
        feature_dir = Path(f"./inference/temp_out_{gpu_id}")
        output_dir = Path(f"./inference/output_{gpu_id}")
        mert_dir = feature_dir / "mert"
        
        safe_remove_dir(feature_dir)
        safe_remove_dir(output_dir)
        feature_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        mert_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load & Process Audio
        import librosa
        try:
            waveform_np, sample_rate = librosa.load(audio_path, sr=None, mono=False)
            waveform = torch.from_numpy(waveform_np)
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
        except Exception as e:
            # print(f"❌ Audio Load Error: {e}")
            return None
        
        waveform = pad_to_30_seconds(waveform, sample_rate)
        if waveform.shape[0] > 1: waveform = waveform.mean(dim=0).unsqueeze(0)
        waveform = waveform.squeeze()
        waveform, sample_rate = resample_waveform(waveform, sample_rate, resample_rate)

        # 2. Extract MERT Features
        duration_sec = waveform.shape[-1] / sample_rate
        is_split = duration_sec > 30.0
        
        if is_split:
            segments = split_audio(waveform, sample_rate)
            for i, seg in enumerate(segments):
                self.feature_extractor.extract_features_from_segment(seg, sample_rate, os.path.join(mert_dir, f"segment_{i}.npy"))
        else:
            self.feature_extractor.extract_features_from_segment(waveform, sample_rate, os.path.join(mert_dir, "segment_0.npy"))

        segment_embeddings = []
        for filename in sorted(os.listdir(mert_dir)):
            if filename.endswith('.npy'):
                seg = np.load(os.path.join(mert_dir, filename))
                concat = np.concatenate([seg[:, 5, :], seg[:, 6, :]], axis=1)
                segment_embeddings.append(np.squeeze(concat))

        if len(segment_embeddings) > 0:
            final_embedding_mert = torch.from_numpy(np.mean(segment_embeddings, axis=0)).to(self.device)
        else:
            final_embedding_mert = torch.zeros((1536,)).to(self.device)

        # 3. Chord & Key Extraction
        try:
            feature, feature_per_second, _ = audio_file_to_features(audio_path, self.config)
            feature = feature.T
            feature = (feature - self.mean) / self.std
        except Exception as e:
            return None 

        # BTC Model Inference (Chords)
        n_timestep = self.config.model['timestep']
        num_pad = n_timestep - (feature.shape[0] % n_timestep)
        feature = np.pad(feature, ((0, num_pad), (0, 0)), mode="constant")
        num_instance = feature.shape[0] // n_timestep
        
        lines = []
        time_unit = feature_per_second
        start_time = 0.0
        prev_chord = None
        
        with torch.no_grad():
            self.btc_model.eval()
            feat_tensor = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(self.device)
            for t in range(num_instance):
                out, _ = self.btc_model.self_attn_layers(feat_tensor[:, n_timestep * t:n_timestep * (t + 1), :])
                pred, _ = self.btc_model.output_layer(out)
                pred = pred.squeeze()
                
                for i in range(n_timestep):
                    curr = pred[i].item()
                    if t == 0 and i == 0:
                        prev_chord = curr
                        continue
                    if curr != prev_chord:
                        lines.append(f"{start_time:.3f} {time_unit * (n_timestep * t + i):.3f} {self.idx_to_voca[prev_chord]}\n")
                        start_time = time_unit * (n_timestep * t + i)
                        prev_chord = curr

        save_path = os.path.join(feature_dir, "temp.lab")
        with open(save_path, 'w') as f: f.writelines(lines)
        
        midi = pm.PrettyMIDI()
        inst = pm.Instrument(program=0)
        intervals, chords = mir_eval.io.load_labeled_intervals(save_path)
        
        for i, (interval, chord) in enumerate(zip(intervals, chords)):
            root, bitmap, _ = mir_eval.chord.encode(chord)
            for p in range(12):
                if mir_eval.chord.rotate_bitmap_to_root(bitmap, root)[p] == 1.0:
                    inst.notes.append(pm.Note(velocity=100, pitch=p+48, start=interval[0], end=interval[1]))
        
        midi.instruments.append(inst)
        midi_path = save_path.replace('.lab', '.midi')
        midi.write(midi_path)
        
        try:
            midi_obj = converter.parse(midi_path)
            key_sig = str(midi_obj.analyze('key'))
            key_parts = key_sig.split()
            sanitized_key = sanitize_key_signature(key_parts[0])
            key_type = key_parts[1] if len(key_parts) > 1 else 'major'
            mode_tensor = torch.tensor([self.mode_to_idx.get(key_type, 0)], dtype=torch.long).to(self.device)
        except:
            sanitized_key = "C"
            key_type = "major"
            mode_tensor = torch.tensor([0], dtype=torch.long).to(self.device)

        converted_lines = normalize_chord(save_path, sanitized_key, key_type)
        norm_path = save_path.replace(".lab", "_norm.lab")
        with open(norm_path, 'w') as f: f.writelines(converted_lines)

        chords = []
        if os.path.exists(norm_path):
            with open(norm_path, 'r') as f:
                for line in f:
                    _, _, c = line.strip().split()
                    chords.append(c)
        else:
            chords = ["N"]

        encoded_chords = []
        encoded_root = []
        encoded_attr = []
        
        for c in chords:
            parts = c.split(":")
            root_id = self.chordRootDic.get(parts[0], 0)
            attr_id = self.chordAttrDic.get(parts[1], 1) if len(parts) > 1 else 0
            encoded_root.append(root_id)
            encoded_attr.append(attr_id)
            encoded_chords.append(self.chord_to_idx.get(c, 0))

        max_seq = 100
        if len(encoded_chords) > max_seq:
            encoded_chords = encoded_chords[:max_seq]
            encoded_root = encoded_root[:max_seq]
            encoded_attr = encoded_attr[:max_seq]
        else:
            pad = [0] * (max_seq - len(encoded_chords))
            encoded_chords += pad
            encoded_root += pad
            encoded_attr += pad

        inp = {
            "x_mert": final_embedding_mert.unsqueeze(0).to(self.device),
            "x_chord": torch.tensor(encoded_chords, dtype=torch.long).unsqueeze(0).to(self.device),
            "x_chord_root": torch.tensor(encoded_root, dtype=torch.long).unsqueeze(0).to(self.device),
            "x_chord_attr": torch.tensor(encoded_attr, dtype=torch.long).unsqueeze(0).to(self.device),
            "x_key": mode_tensor.unsqueeze(0).to(self.device)
        }

        clf_out, reg_out = self.music2emo_model(inp)
        
        probs = torch.sigmoid(clf_out).squeeze().tolist()
        valence, arousal = reg_out.squeeze().tolist()
        
        tag_list = np.load("./inference/data/tag_list.npy")[127:]
        mood_names = [t.replace("mood/theme---", "") for t in tag_list]
        
        # Get All Moods (Sorted by Confidence)
        scored_moods = [{"mood": m, "score": p} for m, p in zip(mood_names, probs)]
        scored_moods.sort(key=lambda x: x["score"], reverse=True)
        
        # 1. Start with Valence/Arousal
        result = {
            "Valence": round(valence, 4),
            "Arousal": round(arousal, 4)
        }

        # 2. Dynamically add ALL moods
        for i, item in enumerate(scored_moods):
            idx = i + 1 
            result[f"Mood_{idx}"] = item['mood']
            result[f"Score_{idx}"] = round(item['score'], 4)

        return result

# =================================================
# 4. PARALLEL EXECUTION LOGIC
# =================================================

def gpu_worker(rank, folder_list):
    """
    Worker process to run on a specific GPU.
    rank: GPU ID (0, 1, 2, or 3)
    folder_list: List of folders assigned to this GPU
    """
    device_name = f"cuda:{rank}"
    print(f"🚀 [GPU {rank}] Worker started. Processing {len(folder_list)} folders on {device_name}.")
    
    # Initialize Model ONCE per process
    try:
        model = Music2emoBatch(device=device_name)
    except Exception as e:
        print(f"❌ [GPU {rank}] Model Init Failed: {e}")
        traceback.print_exc()
        return

    # Process Assigned Folders
    for video_folder in tqdm(folder_list, desc=f"GPU {rank} Progress", position=rank):
        folder_start_time = time.time() # <--- Folder Timer Start
        
        folder_name = os.path.basename(video_folder)
        scene_files = sorted(glob.glob(os.path.join(video_folder, "scene_*.mp4")))
        
        if not scene_files: continue
        
        csv_data = []
        
        for scene_path in scene_files:
            scene_name = os.path.basename(scene_path)
            
            # Extract Audio (Pass GPU ID to create unique temp files)
            wav_path = extract_audio_ffmpeg(scene_path, rank)
            
            result = None
            if wav_path and os.path.exists(wav_path):
                try:
                    result = model.predict_file(wav_path, rank)
                except Exception as e:
                    # print(f"❌ [GPU {rank}] Error processing {scene_name}: {e}")
                    pass
                finally:
                    if os.path.exists(wav_path):
                        os.remove(wav_path)
            
            if result:
                row = {'Scene': scene_name}
                row.update(result)
                csv_data.append(row)
            else:
                csv_data.append({'Scene': scene_name, 'Valence': 0, 'Arousal': 0, 'Mood_1': 'Error', 'Score_1': 0})

        # Save CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            out_path = os.path.join(video_folder, f"{folder_name}_mood_v2.csv")
            df.to_csv(out_path, sep=CSV_SEP, index=False)
            
        folder_end_time = time.time() # <--- Folder Timer End
        duration = folder_end_time - folder_start_time
        # Optional: Print duration if tqdm is not enough
        # print(f"[GPU {rank}] Finished {folder_name} in {duration:.2f}s")

    print(f"✅ [GPU {rank}] Finished all assigned folders.")

def main():
    # Force 'spawn' for CUDA multiprocessing
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    if not os.path.exists(ROOT_DIRECTORY):
        print(f"❌ Error: Data directory {ROOT_DIRECTORY} not found.")
        return

    # 1. Get all video folders
    all_subdirs = [f.path for f in os.scandir(ROOT_DIRECTORY) if f.is_dir()]
    # Filter hidden folders
    all_subdirs = [d for d in all_subdirs if not os.path.basename(d).startswith('.')]
    
    total_folders = len(all_subdirs)
    print(f"📦 Total Folders Found: {total_folders}")
    
    # 2. Split into 4 chunks
    num_gpus = 4
    if total_folders == 0:
        print("No folders to process.")
        return

    # Numpy array_split handles uneven splits gracefully
    chunks = np.array_split(all_subdirs, num_gpus)
    
    # 3. Launch Processes
    processes = []
    print(f"⚡ Launching {num_gpus} parallel processes...")
    
    for rank in range(num_gpus):
        # Convert numpy array back to list
        chunk_list = chunks[rank].tolist()
        
        if len(chunk_list) == 0:
            print(f"⚠️ GPU {rank} has no work assigned (not enough folders).")
            continue
            
        p = mp.Process(target=gpu_worker, args=(rank, chunk_list))
        p.start()
        processes.append(p)
    
    # 4. Wait for completion
    for p in processes:
        p.join()
        
    print("🎉 All GPU processes completed.")

if __name__ == "__main__":
    main()