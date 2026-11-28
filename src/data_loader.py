import os
import glob
import pandas as pd

def get_binetflow_files(dataset_path):
    """
    Returns a dictionary mapping scenario integer (1..13) to the absolute path
    of its corresponding .binetflow file.
    """
    files_map = {}
    for i in range(1, 14):
        folder_path = os.path.join(dataset_path, str(i))
        if os.path.isdir(folder_path):
            binetflow_files = glob.glob(os.path.join(folder_path, "*.binetflow"))
            if binetflow_files:
                files_map[i] = os.path.abspath(binetflow_files[0])
    return files_map

def load_scenario_data(file_path):
    """
    Loads a .binetflow file, cleans columns, and returns a Pandas DataFrame.
    """
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    
    # Strip whitespace from key string columns to avoid graph routing issues
    for col in ['SrcAddr', 'DstAddr', 'Dir', 'Label']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    # Parse TotPkts safely
    if 'TotPkts' in df.columns:
        df['TotPkts'] = pd.to_numeric(df['TotPkts'], errors='coerce').fillna(0).astype(int)
        
    return df

def is_bot_flow(label):
    """
    Checks if a flow label contains BOTNET, MALWARE, or CC (case-insensitive).
    """
    lbl_lower = str(label).lower()
    return any(kw in lbl_lower for kw in ['botnet', 'malware', 'cc'])
