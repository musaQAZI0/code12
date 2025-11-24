import os
import json
import re
from datetime import datetime
from typing import Any, Dict, List

def ensure_directory_exists(path: str):
    os.makedirs(path, exist_ok=True)

def get_timestamped_path(base_path: str, filename: str, extension: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name, _ = os.path.splitext(filename)
    new_filename = f"{name}_{timestamp}.{extension}"
    return os.path.join(base_path, new_filename)

def load_json_safe(filepath: str, default: Any = None) -> Any:
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}. Using default.")
        return default
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Error loading JSON from {filepath}: {e}. Using default.")
        return default

def save_json_safe(data: Any, filepath: str):
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"❌ Error saving JSON to {filepath}: {e}")

def save_jsonl_safe(data: List[Dict[str, Any]], filepath: str):
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"❌ Error saving JSONL to {filepath}: {e}")

def sanitize_filename(name: str) -> str:
    name = re.sub(r'[-\s]+', '_', name)
    name = re.sub(r'[^\w\-_]', '', name)
    name = name[:100] if len(name) > 100 else name
    return name.lower()
    

def load_stage1_data(input_dir_or_file: str) -> List[Dict[str, Any]]:

    all_patient_data = []
    files_to_process = []

    if os.path.isfile(input_dir_or_file) and input_dir_or_file.endswith('.jsonl'):
        files_to_process = [input_dir_or_file]
    elif os.path.isdir(input_dir_or_file):
        for root, dirs, files in os.walk(input_dir_or_file):
            for filename in files:
                if filename.endswith('.jsonl'):
                    full_path = os.path.join(root, filename)
                    files_to_process.append(full_path)
        
        if not files_to_process:
            print(f"No .jsonl files found in directory '{input_dir_or_file}' or its subdirectories.")
    else:
        raise ValueError(f"Input path '{input_dir_or_file}' is neither a .jsonl file nor a directory.")

    for file_path in files_to_process:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        message = json.loads(line)
                        if message.get("speaker") == "Patient":
                            patient_message_data = {
                                "text": message.get("text", "").strip(),
                                "patient_id": message.get("patient_id_in_group") or message.get("patient_id"),
                                "global_patient_id": message.get("global_patient_id"),
                                "group_id": message.get("group_id"),
                                "topic": message.get("topic"),
                                "persona": message.get("persona", {}),
                                "source_file": os.path.relpath(file_path, input_dir_or_file), # More informative path
                                "line_number": line_num
                            }
                            if len(patient_message_data["text"]) > 5:
                                all_patient_data.append(patient_message_data)
                                
                    except json.JSONDecodeError:
                        print(f"Warning: Skipping invalid JSON line {line_num} in {file_path}")
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            raise 

    return all_patient_data
    
    
def find_latest_data_folder(output_base_dir: str) -> str:
    if not os.path.exists(output_base_dir):
        raise FileNotFoundError(f"Output base directory not found: {output_base_dir}")

    timestamped_folders = [
        f for f in os.listdir(output_base_dir)
        if os.path.isdir(os.path.join(output_base_dir, f)) and is_timestamped_folder(f)
    ]

    if not timestamped_folders:
        raise FileNotFoundError(f"No timestamped folders found in: {output_base_dir}")

    latest_folder = sorted(timestamped_folders, reverse=True)[0]
    latest_folder_path = os.path.join(output_base_dir, latest_folder)

    data_files = [f for f in os.listdir(latest_folder_path) if f.endswith(('.json', '.jsonl'))]
    if not data_files:
        raise FileNotFoundError(f"No data file (.json or .jsonl) found in the latest folder: {latest_folder_path}")

    data_file = next((f for f in data_files if f.endswith('.jsonl')), data_files[0])
    return os.path.join(latest_folder_path)
    
    
def is_timestamped_folder(name: str) -> bool:
    try:
        datetime.strptime(name, "%Y-%m-%d_%H-%M-%S")
        return True
    except ValueError:
        return False
        

def load_patient_data_from_file(file_path: str):
    patient_data = []
    try:
        if file_path.endswith('.jsonl'):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        patient_data.append(json.loads(line.strip()))
        elif file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    patient_data.extend(data)
                elif isinstance(data, dict) and 'data' in data and isinstance(data['data'], list):
                    patient_data.extend(data['data'])
                else:
                    raise ValueError(f"Unexpected JSON structure in {file_path}.")
        else:
            raise ValueError(f"Unsupported file type: {file_path}")
    except Exception as e:
        raise ValueError(f"Error loading data from {file_path}: {e}")
    if not patient_data:
        raise ValueError("No patient data found in the file.")
    return patient_data

def preprocess_patient_data(patient_data: list, nlp_model):
    processed_data = []
    for item in patient_data:
        original_text = item['text']
        doc = nlp_model(original_text)
        for sent in doc.sents:
            cleaned_sent_text = sent.text.strip()
            if cleaned_sent_text and len(cleaned_sent_text) > 5:
                new_item = item.copy()
                new_item['text'] = cleaned_sent_text
                new_item['source_utterance'] = original_text
                new_item['sentence_in_utterance'] = sent.text
                processed_data.append(new_item)
    return processed_data
