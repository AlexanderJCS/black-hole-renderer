import os
import re

directory = "../output/render_2026-03-25_21-59-30"

# Match pattern like frame_123.456.exr
pattern = re.compile(r"frame_(\d+\.\d+)\.exr")

files = []

# Collect matching files with their numeric value
for filename in os.listdir(directory):
    match = pattern.match(filename)
    if match:
        value = float(match.group(1))
        files.append((value, filename))

# Sort by the floating-point number
files.sort()

# Rename sequentially
for i, (_, filename) in enumerate(files):
    old_path = os.path.join(directory, filename)
    new_name = f"frame_{i}.exr"
    new_path = os.path.join(directory, new_name)

    os.rename(old_path, new_path)

print("Renaming complete.")