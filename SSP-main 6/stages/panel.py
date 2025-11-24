import csv
import random
import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional
from config.settings import settings
from utils.helpers import *
from openai import OpenAI

client = OpenAI(api_key=settings.OPENAI_API_KEY)

def load_stage1_config(config_path: str) -> List[Dict[str, Any]]:
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def generate_fallback_personas(num_personas: int, topic: str, start_idx: int = 0) -> List[Dict[str, Any]]:
    """Generate basic fallback personas when LLM fails"""
    personas = []
    for i in range(num_personas):
        persona = {
            "patient_id": f"patient_{start_idx + i + 1:03d}",
            "name": f"Patient{start_idx + i + 1}",
            "age": 50 + (i % 30),
            "gender": ["male", "female"][i % 2],
            "topic": topic,
            "demographics": {
                "location": "City, State",
                "occupation": "Professional",
                "education": "College",
                "socioeconomic_status": "Middle",
                "ethnicity": "Various"
            },
            "lifestyle": {
                "diet": "Balanced",
                "physical_activity": "Moderate",
                "habits": ["healthy lifestyle"],
                "social_life": "Active"
            },
            "health_background": {
                "medical_history": f"Relevant to {topic}",
                "current_condition": "Stable",
                "medications": [],
                "family_history": "No significant history"
            },
            "psychological_profile": {
                "personality": "Balanced",
                "fears_concerns": ["health concerns"],
                "values_motivations": ["wellness"]
            },
            "goals": ["improve health"],
            "communication_style": "Direct",
            "relationship_to_topic": f"Patient with {topic}"
        }
        personas.append(persona)
    return personas

def generate_multiple_personas_batch(num_patients: int, topic: str, rules: str = "", max_retries: int = 3) -> List[Dict[str, Any]]:
    batch_size = min(7, num_patients)
    all_personas = []

    batches_needed = (num_patients + batch_size - 1) // batch_size
    for batch_num in range(batches_needed):
        start_idx = batch_num * batch_size
        end_idx = min(start_idx + batch_size, num_patients)
        current_batch_size = end_idx - start_idx

        prompt = f"""
You are an expert healthcare researcher. Generate exactly {current_batch_size} diverse, realistic patient personas for: "{topic}".

Rules: {rules}

Make each persona unique with varied:
- Ages (20-85), genders, ethnicities, locations
- Socioeconomic backgrounds (low income to wealthy)
- Relationships to topic (diagnosed, at-risk, family history, caregiver)
- Personalities and communication styles
- Education levels and occupations

Return ONLY a valid JSON array with {current_batch_size} personas. Each must have:

{{
  "name": "FirstName",
  "age": number,
  "gender": "male/female/other",
  "topic": "{topic}",
  "demographics": {{
    "location": "City, State",
    "occupation": "job title",
    "education": "education level",
    "socioeconomic_status": "Low/Middle/Upper",
    "ethnicity": "ethnicity"
  }},
  "lifestyle": {{
    "diet": "brief description",
    "physical_activity": "activity level",
    "habits": ["habit1", "habit2"],
    "social_life": "social description"
  }},
  "health_background": {{
    "medical_history": "relevant history",
    "current_condition": "current status",
    "medications": ["med1", "med2"],
    "family_history": "family medical history"
  }},
  "psychological_profile": {{
    "personality": "personality type",
    "fears_concerns": ["concern1", "concern2"],
    "values_motivations": ["value1", "value2"]
  }},
  "goals": ["goal1", "goal2"],
  "communication_style": "communication preference",
  "relationship_to_topic": "relationship description"
}}

JSON array only, no other text. Keep each persona concise to stay within token limits.
"""

        profile_data = None
        retry_count = 0

        # Retry logic for failed batches
        while retry_count < max_retries and (profile_data is None or len(profile_data) < current_batch_size):
            try:
                response = client.chat.completions.create(
                    model=settings.DEFAULT_MODEL,
                    messages=[
                        {"role": "system", "content": "Generate valid JSON arrays of patient personas. Be concise to avoid token limits."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.8,
                    max_tokens=4000  # Add explicit token limit to prevent cutoffs
                )

                response_content = response.choices[0].message.content
                if response_content is None:
                    raise ValueError("Empty response from API")
                response_text = response_content.strip()

                # Try multiple parsing strategies
                parsing_attempts = [
                    lambda x: json.loads(x),
                    lambda x: json.loads(x.split("```json", 1)[1].split("```", 1)[0]) if "```json" in x else None,
                    lambda x: json.loads(x.split("```", 1)[1].split("```", 1)[0]) if x.count("```") >= 2 else None
                ]

                for attempt_func in parsing_attempts:
                    try:
                        result = attempt_func(response_text)
                        if result and isinstance(result, list) and len(result) > 0:
                            profile_data = result
                            break
                    except:
                        continue

                # If we got valid data but not enough, retry
                if profile_data and len(profile_data) < current_batch_size:
                    print(f"⚠️ Batch {batch_num + 1} returned {len(profile_data)}/{current_batch_size} personas. Retrying... (attempt {retry_count + 1}/{max_retries})")
                    retry_count += 1
                    if retry_count >= max_retries:
                        # Fill remaining with fallback
                        missing_count = current_batch_size - len(profile_data)
                        fallback = generate_fallback_personas(missing_count, topic, start_idx + len(profile_data))
                        profile_data.extend(fallback)
                elif profile_data:
                    # Success - we have enough personas
                    break
                else:
                    # No valid data, retry
                    retry_count += 1
                    if retry_count < max_retries:
                        print(f"⚠️ Could not parse JSON from batch {batch_num + 1}. Retrying... (attempt {retry_count + 1}/{max_retries})")

            except Exception as e:
                retry_count += 1
                print(f"⚠️ Error in batch {batch_num + 1}: {e}. Retrying... (attempt {retry_count}/{max_retries})")
                if retry_count >= max_retries:
                    print(f"❌ Max retries reached for batch {batch_num + 1}. Using fallback personas.")

        # Final fallback if all retries failed
        if not profile_data or len(profile_data) == 0:
            print(f"⚠️ All retries failed for batch {batch_num + 1}. Using fallback personas.")
            profile_data = generate_fallback_personas(current_batch_size, topic, start_idx)

        # Assign patient IDs and topics
        for i, persona in enumerate(profile_data[:current_batch_size]):
            if isinstance(persona, dict):
                persona["patient_id"] = f"patient_{start_idx + i + 1:03d}"
                persona["topic"] = topic

        # Only add valid dict personas
        valid_personas = [p for p in profile_data[:current_batch_size] if isinstance(p, dict)]
        all_personas.extend(valid_personas)

        print(f"✓ Batch {batch_num + 1}/{batches_needed}: Generated {len(valid_personas)}/{current_batch_size} personas")

    final_count = len(all_personas[:num_patients])
    if final_count < num_patients:
        print(f"⚠️ Generated {final_count}/{num_patients} personas. Adding fallback personas for remaining {num_patients - final_count}.")
        missing_personas = generate_fallback_personas(num_patients - final_count, topic, final_count)
        all_personas.extend(missing_personas)

    return all_personas[:num_patients]

def generate_patients_for_topic(num_patients: int, topic: str, rules: str) -> List[Dict[str, Any]]:
    return generate_multiple_personas_batch(num_patients, topic, rules)

def generate_all_patients(config: List[Dict[str, Any]], num_patients: int) -> List[Dict[str, Any]]:
    all_patients = []
    topics_config = config if isinstance(config, list) else [config]
    
    if not topics_config:
        return []
    
    patients_per_topic = num_patients // len(topics_config)
    remaining = num_patients % len(topics_config)
    
    for i, topic_config in enumerate(topics_config):
        if isinstance(topic_config, dict):
            topic = topic_config.get("topic", "general")
            rules = topic_config.get("rules", "")
        else:
            topic = str(topic_config)
            rules = ""
        
        count = patients_per_topic + (1 if i < remaining else 0)
        topic_patients = generate_patients_for_topic(count, topic, rules)
        
        if len(topic_patients) < count:
            print(f"⚠️ Only generated {len(topic_patients)} personas for {topic} due to model token limit, expected {count}")
        
        all_patients.extend(topic_patients)
    
    return all_patients

def load_survey_schemas(survey_dir: str) -> List[Dict[str, Any]]:
    survey_files = []
    try:
        latest_folder = find_latest_data_folder(survey_dir)
        for f in os.listdir(latest_folder):
            if f.endswith(".json"):
                survey_files.append(os.path.join(latest_folder, f))
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return []

    schemas = []
    for file_path in survey_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            schema = json.load(f)
            schemas.append(schema)
    return schemas

def assign_survey_to_patient(patient: Dict[str, Any], survey_schema: Dict[str, Any]) -> Dict[str, Any]:
    survey_copy = json.loads(json.dumps(survey_schema))
    survey_copy["patient_id"] = patient["patient_id"]
    survey_copy["persona"] = patient
    survey_copy["topic"] = patient.get("topic", survey_schema.get("topic", "general"))
    return survey_copy

def fill_survey_with_llm(patient: Dict[str, Any], survey: Dict[str, Any], temperature: float = 0.4) -> Dict[str, Any]:
    persona_desc = json.dumps(patient, indent=2)
    survey_desc = json.dumps(survey["questions"], indent=2)

    prompt = f"""
You are a patient with the following persona:
{persona_desc}

Please answer the following survey questions as this persona would. Answer truthfully based on your profile, experiences, and current situation.
Consider your relationship to the topic, your personality, values, fears, and communication style when responding.

Return ONLY a JSON object mapping question IDs to your answers. Do not include any other text.

Survey Questions:
{survey_desc}
"""

    response = client.chat.completions.create(
        model=settings.DEFAULT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=2000
    )

    response_content = response.choices[0].message.content
    if response_content is None:
        response_content = ""
    content = response_content.strip()
    
    try:
        cleaned_content = content
        
        if cleaned_content.startswith("```"):
            if cleaned_content.startswith("```json"):
                cleaned_content = cleaned_content[7:]
            else:
                cleaned_content = cleaned_content[3:]
                
        if cleaned_content.endswith("```"):
            cleaned_content = cleaned_content[:-3]
            
        cleaned_content = cleaned_content.strip()
        
        if not cleaned_content:
            raise json.JSONDecodeError("Empty content", "", 0)
            
        answers = json.loads(cleaned_content)
        survey["answers"] = answers
        return survey
    except json.JSONDecodeError as e:
        print(f"⚠️ Failed to parse LLM response as JSON. Error: {e}. Response was: {content}")
        survey["answers"] = {}
        return survey
    except Exception as e:
        print(f"⚠️ Unexpected error parsing LLM response: {e}. Response was: {content}")
        survey["answers"] = {}
        return survey

def run_survey_for_patients(patients: List[Dict[str, Any]], schemas: List[Dict[str, Any]], time_label: str) -> List[Dict[str, Any]]:
    results = []
    for patient in patients:
        topic = patient.get("topic", "general")
        schema = next((s for s in schemas if s.get("topic", "general").lower() == topic.lower()), schemas[0] if schemas else {})
        if not schema:
            print(f"⚠️ No schema found for topic '{topic}'. Skipping patient {patient['patient_id']}.")
            continue
        assigned_survey = assign_survey_to_patient(patient, schema)
        filled_survey = fill_survey_with_llm(patient, assigned_survey)
        filled_survey["time_label"] = time_label
        results.append(filled_survey)
    return results

def convert_likert_to_score(answer: Any) -> int:
    if isinstance(answer, int):
        if 1 <= answer <= 5:
            return answer
        return 0
    
    if isinstance(answer, str):
        answer_lower = answer.lower().strip()
        if answer_lower.isdigit():
            score = int(answer_lower)
            if 1 <= score <= 5:
                return score
        
        #mapping incase change the scale
        likert_mapping = {
            #Frequency scale
            'never': 1, 'none': 1, 'not at all': 1,
            'rarely': 2, 'seldom': 2, 'almost never': 2,
            'sometimes': 3, 'occasionally': 3, 'neutral': 3, 'moderate': 3,
            'often': 4, 'frequently': 4, 'usually': 4,
            'always': 5, 'very often': 5, 'extremely': 5, 'all the time': 5,
            #Agreement scale
            'strongly disagree': 1, 'completely disagree': 1,
            'disagree': 2, 'somewhat disagree': 2,
            'neither agree nor disagree': 3, 'undecided': 3,
            'agree': 4, 'somewhat agree': 4,
            'strongly agree': 5, 'completely agree': 5,
            #Satisfaction scale
            'very dissatisfied': 1, 'very unsatisfied': 1,
            'dissatisfied': 2, 'unsatisfied': 2,
            'satisfied': 4, 'neutral': 3,
            'very satisfied': 5, 'extremely satisfied': 5,
            #Quality scale
            'very poor': 1, 'poor': 2, 'fair': 3, 'good': 4, 'excellent': 5,
            #Intensity scale
            'very low': 1, 'low': 2, 'medium': 3, 'high': 4, 'very high': 5,
            #Boolean-like responses
            'yes': 4, 'true': 4, 'no': 2, 'false': 2,
            #Common variations
            '1': 1, '2': 2, '3': 3, '4': 4, '5': 5,
            'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5
        }
        
        if answer_lower in likert_mapping:
            return likert_mapping[answer_lower]
        
        for phrase, score in likert_mapping.items():
            if phrase in answer_lower:
                return score
    
    print(f"⚠️ Could not parse Likert response: '{answer}' - assigning score 0")
    return 0

def calculate_scores(survey_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scored = []
    for result in survey_results:
        total_score = 0
        question_scores = {}
        
        for qid, answer in result.get("answers", {}).items():
            question = None
            for q in result.get("questions", []):
                if str(q.get("id", "")) == str(qid) or str(q.get("question_id", "")) == str(qid):
                    question = q
                    break
            
            likert_score = convert_likert_to_score(answer)
            question_scores[qid] = {
                'original_answer': answer,
                'likert_score': likert_score
            }
            
            weight = 1
            if question and "weight" in question:
                weight = question["weight"]
            
            weighted_score = likert_score * weight
            total_score += weighted_score
        
        result["total_score"] = total_score
        result["question_scores"] = question_scores
        scored.append(result)
    
    return scored

def save_survey_results(results: List[Dict[str, Any]], output_dir: str, time_label: str):

    time_folder = os.path.join(output_dir, time_label.lower())
    ensure_directory_exists(time_folder)
    json_path = os.path.join(time_folder, "survey_results.json")
    jsonl_path = os.path.join(time_folder, "survey_results.jsonl")
    csv_path = os.path.join(time_folder, "survey_results.csv")
    save_json_safe(results, json_path)
    save_jsonl_safe(results, jsonl_path)

    if not results:
        return time_folder

    csv_data = []
    all_question_ids = set()
    
    for result in results:
        row = {
            "patient_id": result["patient_id"],
            "topic": result.get("topic", ""),
            "time_label": result["time_label"],
            "total_score": result.get("total_score", 0)
        }
        for qid, answer in result.get("answers", {}).items():
            row[f"q_{qid}"] = answer
            all_question_ids.add(qid)
        csv_data.append(row)

    if csv_data:
        fieldnames = ["patient_id", "topic", "time_label", "total_score"]
        for qid in sorted(all_question_ids, key=lambda x: str(x)):
            fieldnames.append(f"q_{qid}")
            fieldnames.append(f"q_{qid}_score")
        for i, result in enumerate(results):
            question_scores = result.get("question_scores", {})
            for qid, score_info in question_scores.items():
                csv_data[i][f"q_{qid}_score"] = score_info.get('likert_score', 0)
            
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
    
    return time_folder

def create_line_graphs_for_time_point(csv_file: str, time_label: str, output_dir: str):
    df = pd.read_csv(csv_file)
    topics = df['topic'].unique()
    
    for topic in topics:
        topic_data = df[df['topic'] == topic]
        if topic_data.empty:
            continue
    
        topic_data = topic_data.sort_values('patient_id')
        plt.figure(figsize=(12, 8))
        patient_numbers = []
        for pid in topic_data['patient_id']:
            try:
                num = int(pid.split('_')[-1])
                patient_numbers.append(num)
            except (ValueError, IndexError):
                patient_numbers.append(len(patient_numbers) + 1)
        
        plt.plot(patient_numbers, topic_data['total_score'], 
                marker='o', linewidth=2, markersize=8, 
                color='steelblue', markerfacecolor='lightblue', 
                markeredgecolor='steelblue', markeredgewidth=2)
        
        for x, y in zip(patient_numbers, topic_data['total_score']):
            plt.annotate(f'{int(y)}', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontweight='bold', fontsize=9)
        
        plt.xlabel('Patient Number', fontsize=12, fontweight='bold')
        plt.ylabel('Total Score', fontsize=12, fontweight='bold')
        plt.title(f'Patient Scores at {time_label} - {topic}', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(patient_numbers)
        y_min, y_max = plt.ylim()
        plt.ylim(y_min - (y_max - y_min) * 0.1, y_max + (y_max - y_min) * 0.1)
        plt.tight_layout()
        graph_filename = f'line_graph_{time_label.lower()}_{topic.replace(" ", "_").lower()}.png'
        graph_path = os.path.join(output_dir, graph_filename)
        plt.savefig(graph_path, dpi=300, bbox_inches='tight')
        plt.close()

def save_patient_list(patients: List[Dict[str, Any]], output_dir: str):
    patients_folder = os.path.join(output_dir, "patients")
    ensure_directory_exists(patients_folder)
    
    json_path = os.path.join(patients_folder, "patients.json")
    csv_path = os.path.join(patients_folder, "patients.csv")
    
    save_json_safe(patients, json_path)
    
    if patients:
        # Flatten nested dictionaries for CSV
        flattened_patients = []
        for patient in patients:
            flat_patient = {}
            for key, value in patient.items():
                # Normalize key to lowercase for consistency
                key_normalized = key.lower()
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        # Normalize subkey to lowercase as well
                        subkey_normalized = subkey.lower()
                        flat_patient[f"{key_normalized}_{subkey_normalized}"] = subvalue if not isinstance(subvalue, list) else "; ".join(map(str, subvalue))
                elif isinstance(value, list):
                    flat_patient[key_normalized] = "; ".join(map(str, value))
                else:
                    flat_patient[key_normalized] = value
            flattened_patients.append(flat_patient)
        
        if flattened_patients:
            fieldnames = flattened_patients[0].keys()
            with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(flattened_patients)
    
    return patients_folder

def panel(
    time_points: Optional[List[str]] = None,
    time_intervals: Optional[List[int]] = None,#time intervals in seconds between measurements
    config_path: str = settings.DEFAULT_STAGE1_INPUT_DIR,
    survey_schema_dir: str = settings.DEFAULT_STAGE3_OUTPUT_DIR,
    output_dir: str = settings.DEFAULT_STAGE4_OUTPUT_DIR
):
    num_patients = int(input("\nEnter number of patients for the panel: "))

    if time_points is None:#default
        time_points = ['T0', 'T1']
    
    if time_intervals is None:
        time_intervals = [0, 3600]#1 hour difference
    
    if len(time_intervals) != len(time_points):
        print(f"⚠️ Warning: time_intervals length ({len(time_intervals)}) doesn't match time_points length ({len(time_points)})")
        time_intervals = time_intervals[:len(time_points)]
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    main_output_dir = os.path.join(output_dir, f"{timestamp}_panel_study")
    ensure_directory_exists(main_output_dir)
    config = load_stage1_config(config_path)
    patients = generate_all_patients(config, num_patients)
    
    if not patients:
        print("❌ Failed to generate patients. Exiting.")
        return
    
    patient_folder = save_patient_list(patients, main_output_dir)
    schemas = load_survey_schemas(survey_schema_dir)

    if not schemas:
        print("❌ No survey schemas found. Exiting.")
        return

    all_topics = set()
    for patient in patients:
        all_topics.add(patient.get("topic", "general"))
    
    for i, (time_point, interval) in enumerate(zip(time_points, time_intervals)):
        
        if i > 0:
            delay = time_intervals[i] - time_intervals[i-1]
        time_patients = [dict(p) for p in patients]
        for p in time_patients:
            p["time_label"] = time_point
        
        results = run_survey_for_patients(time_patients, schemas, time_point)
        results = calculate_scores(results)
        time_folder = save_survey_results(results, main_output_dir, time_point)
        csv_path = os.path.join(time_folder, "survey_results.csv")

        if os.path.exists(csv_path):
            create_line_graphs_for_time_point(csv_path, time_point, main_output_dir)
    
    # Create summary
    total_graphs = len(time_points) * len(all_topics)
    print("\nDirectory structure:")
    print(f"  {main_output_dir}/")
    print(f"  ├── patients/           (patient personas and data)")
    for time_point in time_points:
        print(f"  ├── {time_point.lower()}/              (survey results for {time_point})")
    print(f"  └── *.png               (line graphs for each time point and topic)")
    
    return True

def extended_panel_study(
    num_time_points: int = 5,
    interval_hours: int = 24,
    config_path: str = settings.DEFAULT_STAGE1_INPUT_DIR,
    survey_schema_dir: str = settings.DEFAULT_STAGE3_OUTPUT_DIR,
    output_dir: str = settings.DEFAULT_STAGE4_OUTPUT_DIR
):
    """
    Convenience function for extended longitudinal studies.
    Args:
        num_time_points: Number of measurement time points
        interval_hours: Hours between each measurement
        config_path: Path to stage 1 configuration
        survey_schema_dir: Directory containing survey schemas
        output_dir: Output directory for results
    """
    time_points = [f'T{i}' for i in range(num_time_points)]
    time_intervals = [i * interval_hours * 3600 for i in range(num_time_points)]
    
    panel(
        time_points=time_points,
        time_intervals=time_intervals,
        config_path=config_path,
        survey_schema_dir=survey_schema_dir,
        output_dir=output_dir
    )

if __name__ == "__main__":
    #Basic 2-point study with line graphs
    panel()
    
    #4-point study with daily intervals
    #panel(
    #    time_points=['Baseline', 'Day1', 'Day3', 'Week1'],
    #    time_intervals=[0, 86400, 259200, 604800]  # 0, 1 day, 3 days, 1 week in seconds
    #)
    
    #Extended study using convenience function
    #extended_panel_study(
    #    num_time_points=7,
    #    interval_hours=12  # Every 12 hours
    #)
