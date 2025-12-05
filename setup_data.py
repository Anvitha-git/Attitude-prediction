#!/usr/bin/env python
"""
Setup script to copy local CSV files into the project data/ folder.
Modify the SOURCE_FILES paths below with your actual file locations.
Then run: python setup_data.py
"""

import os
import shutil
from pathlib import Path

# ============ MODIFY THESE PATHS WITH YOUR LOCAL FILES ============
SOURCE_FILES = {
    'polite.csv': r'C:\Users\Anvitha S\path\to\polite.csv',     # Change this
    'rude.csv': r'C:\Users\Anvitha S\path\to\rude.csv',         # Change this
    'neutral.csv': r'C:\Users\Anvitha S\path\to\neutral.csv',   # Change this
    'sarcastic.csv': r'C:\Users\Anvitha S\path\to\sarcastic.csv', # Change this
}
# ====================================================================

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

def setup_data():
    """Copy CSV files from local system to data/ folder."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    for filename, source_path in SOURCE_FILES.items():
        dest_path = os.path.join(DATA_DIR, filename)
        
        if not os.path.exists(source_path):
            print(f"❌ Not found: {source_path}")
            continue
        
        try:
            shutil.copy2(source_path, dest_path)
            print(f"✓ Copied: {filename} → {dest_path}")
        except Exception as e:
            print(f"❌ Error copying {filename}: {e}")
    
    print("\n✓ Setup complete! Run: python src/data_prep.py --combine")

if __name__ == '__main__':
    setup_data()
