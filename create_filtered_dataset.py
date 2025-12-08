import os
import pandas as pd
import zipfile
import argparse
from pathlib import Path

def create_filtered_dataset(csv_path, source_zips, output_zip):
    print(f"Loading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Filter for rows with both Findings and Impression
    initial_len = len(df)
    df = df.dropna(subset=['section_findings', 'section_impression'])
    print(f"Filtered CSV from {initial_len} to {len(df)} samples.")
    
    # Create a set of needed image paths
    # The CSV has paths like 'train/patient.../view1_frontal.jpg'
    # The Zips have paths like 'PNG/train/patient.../view1_frontal.png'
    needed_paths = set()
    for path in df['path_to_image']:
        # Normalize to expected zip format (png)
        if path.endswith('.jpg'):
            path = path.replace('.jpg', '.png')
        needed_paths.add(path)
    
    print(f"Looking for {len(needed_paths)} specific images...")
    
    found_count = 0
    
    with zipfile.ZipFile(output_zip, 'w', compression=zipfile.ZIP_STORED) as out_z:
        for source_zip in source_zips:
            print(f"Processing source zip: {source_zip}...")
            try:
                with zipfile.ZipFile(source_zip, 'r') as in_z:
                    # Get list of files in this zip
                    file_list = in_z.namelist()
                    
                    for file_path in file_list:
                        # Check if this file is one we need
                        # Handle potential 'PNG/' prefix in source zip
                        # We want to match 'train/patient...'
                        
                        # Normalize file_path for checking
                        # Remove 'PNG/' prefix if present for matching
                        check_path = file_path
                        if check_path.startswith('PNG/'):
                            check_path = check_path[4:]
                            
                        if check_path in needed_paths:
                            # Found a match!
                            # Read the file data
                            file_data = in_z.read(file_path)
                            
                            # Write to output zip
                            # We write it as 'train/patient...' (without PNG prefix) to keep it clean
                            out_z.writestr(check_path, file_data)
                            
                            found_count += 1
                            if found_count % 1000 == 0:
                                print(f"  Extracted {found_count} images so far...")
                                
            except Exception as e:
                print(f"Error reading {source_zip}: {e}")

    print(f"Done! Created {output_zip} with {found_count} images.")
    print(f"You saved space by excluding {len(needed_paths) - found_count} missing images (or they are in other chunks).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a filtered dataset zip from multiple source zips.")
    parser.add_argument("--csv", default="df_chexpert_plus_240401.csv", help="Path to the CSV file")
    parser.add_argument("--output", default="chexpert_filtered_60k.zip", help="Output zip file name")
    parser.add_argument("zips", nargs="+", help="List of source zip files (e.g. chunk_1.zip chunk_2.zip)")
    
    args = parser.parse_args()
    
    create_filtered_dataset(args.csv, args.zips, args.output)
