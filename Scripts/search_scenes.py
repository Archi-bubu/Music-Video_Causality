import pandas as pd
import numpy as np
import torch
import ast
import os
import glob
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity

def load_features(root_folder):
    """
    Loads all CLIP CSV files and combines them into a single DataFrame.
    """
    all_data = []
    
    # Find all _clip_features.csv files recursively
    csv_files = glob.glob(os.path.join(root_folder, "**/*_clip_features.csv"), recursive=True)
    
    print(f"Found {len(csv_files)} feature files.")
    
    for file in csv_files:
        try:
            # Read CSV using the pipe separator
            df = pd.read_csv(file, sep='|')
            
            # The vectors are stored as strings "[0.123, ...]", need to convert back to lists
            # We use ast.literal_eval for safe evaluation
            df['CLIP_Features'] = df['CLIP_Features'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            
            # Add video name for context
            video_name = os.path.basename(os.path.dirname(file))
            df['Video_Source'] = video_name
            
            all_data.append(df)
        except Exception as e:
            print(f"Skipping {file}: {e}")

    if not all_data:
        return pd.DataFrame()
        
    master_df = pd.concat(all_data, ignore_index=True)
    return master_df

def search_video_scenes(query_text, dataframe, top_k=5):
    """
    Encodes the query text and compares it against all scene vectors.
    """
    print(f"Loading model to encode query: '{query_text}'...")
    
    # Load model just for text encoding
    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    
    # 1. Encode Text
    inputs = processor(text=[query_text], return_tensors="pt", padding=True)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        # Normalize the text vector
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        text_vector = text_features.numpy()

    # 2. Prepare Scene Vectors
    # Convert list column to numpy matrix
    # Filter out entries where extraction failed
    valid_df = dataframe[dataframe['CLIP_Features'].apply(lambda x: isinstance(x, list))]
    
    if valid_df.empty:
        print("No valid feature vectors found.")
        return

    scene_matrix = np.array(valid_df['CLIP_Features'].tolist())
    
    # 3. Calculate Cosine Similarity
    # (Dot product of normalized vectors)
    similarities = cosine_similarity(text_vector, scene_matrix)[0]
    
    # 4. Get Top K results
    # Get indices of top scores (sorted descending)
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    print("\n" + "="*50)
    print(f"Top {top_k} matches for: '{query_text}'")
    print("="*50)
    
    for idx in top_indices:
        score = similarities[idx]
        scene = valid_df.iloc[idx]['Scenes']
        video = valid_df.iloc[idx]['Video_Source']
        print(f"Confidence: {score:.4f} | Video: {video} | Scene: {scene}")

if __name__ == "__main__":
    # UPDATE THIS to your dataset location
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"
    
    # 1. Load Data
    print("Loading feature database...")
    df = load_features(ROOT_DIRECTORY)
    
    if not df.empty:
        # 2. Search Loop
        while True:
            user_query = input("\nEnter search query (or 'q' to quit): ")
            if user_query.lower() == 'q':
                break
            
            search_video_scenes(user_query, df)
    else:
        print("No data loaded. Check your root path.")