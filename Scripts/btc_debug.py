import os

# Path to the file causing the error
file_path = "/root/research/BTC-ISMIR19/utils/mir_eval_modules.py"

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}")
    exit(1)

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
patched = False

for line in lines:
    # We look for the start of the function to add initialization
    if "def audio_file_to_features(" in line:
        new_lines.append(line)
        # Add initialization immediately after function definition
        new_lines.append("    feature = None\n") 
        patched = True
    
    # We fix the concatenation logic
    # Old logic often looked like:
    #    feature = np.concatenate((feature, tmp), axis=1)
    # We change it to check if feature is None first
    elif "feature = np.concatenate((feature, tmp), axis=1)" in line:
        # Replace the risky concatenation with a safe check
        indent = line[:line.find("feature")]
        new_lines.append(f"{indent}if feature is None:\n")
        new_lines.append(f"{indent}    feature = tmp\n")
        new_lines.append(f"{indent}else:\n")
        new_lines.append(f"{indent}    feature = np.concatenate((feature, tmp), axis=1)\n")
    else:
        new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Patch applied successfully!" if patched else "Could not find target function to patch.")