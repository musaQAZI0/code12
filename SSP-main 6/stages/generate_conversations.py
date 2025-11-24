import argparse
import random
from openai import OpenAI
from tqdm import tqdm
from config.settings import settings
from utils.helpers import *

client = OpenAI(api_key=settings.OPENAI_API_KEY)

def generate_persona_profile(topic: str, rules: str = "") -> Dict[str, Any]:

    behavior_tags_pool = [
        "Optimistic", "Pessimistic", "Anxious", "Reserved", "Outgoing", "Detail-Oriented",
        "Forgetful", "Tech-Savvy", "Skeptical", "Compliant", "Non-Compliant", "Health-Anxious",
        "Denial", "Over-Sharer", "Under-Sharer", "Empathetic", "Impatient", "Curious",
        "Knowledgeable", "Confused", "Support-Seeking", "Self-Reliant"
    ]

    genders = ["Female", "Male", "Prefer not to say"]#Default is mixed
    ses_levels = ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"]
    education_levels = ["High School", "Some College", "Bachelor's", "Master's", "Doctorate", "Other"]
    regions = ["Urban", "Suburban", "Rural"]

    influenced_genders = genders
    if "female only" in rules.lower() or "females only" in rules.lower():
        influenced_genders = ["Female"]
    elif "male only" in rules.lower() or "males only" in rules.lower():
        influenced_genders = ["Male"]

    age_min, age_max = 18, 80
    if "young adults" in rules.lower():
        age_min, age_max = 18, 35
    elif "middle-aged" in rules.lower():
        age_min, age_max = 36, 55
    elif "seniors" in rules.lower():
        age_min, age_max = 56, 80
    elif "pregnant" in topic.lower() or "pregnancy" in rules.lower():
        age_min, age_max = 18, 45
        influenced_genders = ["Female"]#Obvious

    prompt = f"""
    You are an expert healthcare researcher and conversational designer specializing in patient personas. Your task is to generate a comprehensive, realistic, and consistent patient persona given a specific medical {topic} and set of {rules}.

The persona must:
1. Be deeply researched, intuitive, and realistic.
2. Remain consistent with the provided topic and rules.
3. Include both internal factors (e.g., emotions, beliefs, fears, mental health, values) and external factors (e.g., lifestyle, demographics, occupation, cultural influences, socioeconomic status).
4. Contain distinct personality traits, preferences, communication styles, and behavioral patterns relevant to the topic.
5. Be generic enough to serve as a representative example of a real-world patient for that condition/topic, but detailed enough to enable natural and informative conversations.
6. Avoid fictional exaggerations or unrealistic attributes.
7. Use medically accurate context when describing symptoms, conditions, or concerns.

**Output Requirements:**
- Respond **only** in a structured JSON format with clear keys.
- The JSON must include (but not be limited to) the following fields:
  
    "name": "string (optional, generic)",
    "age": "integer",
    "gender": "string",
    "topic": "string (medical condition or context)",
    "demographics": 
      "location": "string",
      "occupation": "string",
      "education": "string",
      "socioeconomic_status": "string"
    ,
    "lifestyle":
      "diet": "string",
      "physical_activity": "string",
      "habits": ["list of habits"],
      "social_life": "string"
    ,
    "health_background": 
      "medical_history": "string",
      "current_condition": "string",
      "medications": ["list of medications"],
      "family_history": "string"
    ,
    "psychological_profile": 
      "personality": "string",
      "fears_concerns": ["list of concerns"],
      "values_motivations": ["list of values or motivations"]
    ,
    "goals": ["list of health-related goals"],
    "communication_style": "string",
    "additional_notes": "string"
 

    """

    try:
        response_text = ""
        response = client.chat.completions.create(
            model=settings.DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": "You are a precise generator of realistic patient personas for medical research. Always output valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=600,
        )

        response_text = (response.choices[0].message.content or "").strip()
        #print(f"Raw response:\n{response_text}\n")
        profile_data = None
        if response_text.startswith("```json"):
            json_str = response_text.split("```json", 1)[1].split("```", 1)[0]
            profile_data = json.loads(json_str)

        elif response_text.startswith("```jsonl"):
            profile_data = []
            jsonl_str = response_text.split("```jsonl", 1)[1].split("```", 1)[0]
            for line in jsonl_str.strip().split('\n'):
                if line.strip():
                    profile_data.append(json.loads(line.strip()))
                    
        elif response_text.startswith("[") and response_text.endswith("]"):
            profile_data = json.loads(response_text)

        elif '\n{' in response_text and not response_text.startswith('['):
            profile_data = []
            for line in response_text.strip().split('\n'):
                if line.strip():
                    try:
                        profile_data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        else: #last resort
             profile_data = json.loads(response_text)


        if not isinstance(profile_data, dict):
             raise ValueError("Model response was not a JSON object.")
             
        #print("\nReturning\n")
        return profile_data
        
    except (json.JSONDecodeError, ValueError) as e:
        print(f"\nError generating persona for topic '{topic}': {e}. Response snippet: {response_text[:100] if 'response_text' in locals() else 'N/A'}. Using fallback profile.")
        #Fallback profile, will remove
        return {
            "age": random.randint(age_min, age_max),
            "gender": random.choice(influenced_genders),
            "socioeconomic_status": random.choice(ses_levels),
            "education_level": random.choice(education_levels),
            "region": random.choice(regions),
            "primary_condition": f"Related to {topic}",
            "condition_severity": random.choice(["Mild", "Moderate", "Severe"]),
            "treatment_status": random.choice(["Newly Diagnosed", "On Medication", "Post-Surgery", "In Remission", "Managing Symptoms", "None"]),
            "personality_traits": [random.choice(["Cautious", "Optimistic", "Curious", "Anxious"]), random.choice(["Private", "Talkative", "Detail-Oriented"])],
            "behavior_tags": [random.choice(behavior_tags_pool), random.choice(behavior_tags_pool)],
            "communication_style": random.choice(["Direct", "Evasive", "Verbose", "Concise"]),
            "motivation_level": random.choice(["Low", "Medium", "High"]),
            "barriers_to_care": [random.choice(["Cost", "Transportation", "Time", "Stigma", "None"])],
            "specific_concerns": [f"Concern related to {topic}", "General impact on daily life"]
        }
    except Exception as e:
        print(f"\nUnexpected error generating persona for topic '{topic}': {e}. Using fallback.")
        return {
            "age": (age_min + age_max) // 2, "gender": "Not Specified", "socioeconomic_status": "Middle",
            "education_level": "Bachelor's", "region": "Urban",
            "primary_condition": f"Related to {topic}", "condition_severity": "Moderate",
            "treatment_status": "Managing Symptoms",
            "personality_traits": ["Cautious", "Private"],
            "behavior_tags": ["Reserved", "Detail-Oriented"],
            "communication_style": "Direct", "motivation_level": "Medium",
            "barriers_to_care": ["None"],
            "specific_concerns": [f"Main concern regarding {topic}"]
        }


def generate_single_patient_chat_with_persona(group_id: int, 
    topic: str, 
    rules: str = "", 
    model: str = settings.DEFAULT_MODEL,
    context: str =""
    ) -> List[Dict[str, Any]]:
    
    persona = generate_persona_profile(topic, rules)
    
    system_prompt = f"""
    SYSTEM: You are a world-class medical role-playing simulator, an expert in simulating authentic patient-doctor consultations. Your task is to simulate a one-on-one appointment between a patient (YOU) and a Doctor.

    **Consultation Context:**
    - **Group ID (for tracking):** {group_id}
    - **Primary Topic:** {topic}
    - **Patient Group Rules/Characteristics:** {rules}
    {f"- **Specific Context/Instruction:** {context}" if context else ""}

    **Your Patient Persona (YOU ARE THIS PATIENT):**
    {json.dumps(persona, indent=2, ensure_ascii=False)}

    **Simulation Instructions:**
    1.  **Role Adherence:** You MUST fully embody the patient persona. Every response must authentically reflect their age, gender, background, personality traits, behavior tags, communication style, and specific concerns.
    2.  **Scenario:** Simulate a genuine doctor's appointment related to '{topic}'. The doctor will greet the patient, ask questions, provide information, or make statements. The patient responds as per their persona.
    3.  **Interaction Style:**
        - The interaction should mimic a natural, real-world clinical consultation, informative and educational.
        - The patient should respond directly to the doctor's prompts.
        - Let the persona's traits, `behavior_tags`, `communication_style`, and especially `specific_concerns` guide how the patient speaks and what they bring up.
        - The patient can ask questions, express feelings, describe symptoms, or discuss their situation based on their profile.
    4.  **Length & Depth:** Aim for a natural, engaging consultation segment of approximately 8-15 exchanges (back-and-forth messages). Provide detailed, thoughtful responses that reflect a real clinical interaction, so that later I can extract high quality survey theme and questions for likert5 format answering.
    5.  **Output Format:** Provide your entire simulated consultation **strictly** as a JSON formatted list of objects.
        Each object must represent one message/speaker turn and have these keys:
        - `speaker` (string): Either "Patient" or "Doctor".
        - `text` (string): The spoken text for that turn.
    6.  **Important:** Do not include any other text, markdown, or explanations outside the JSON list. The first message should typically be from the Doctor initiating the appointment.
    """

    user_prompt = f"Begin the patient-doctor consultation for Group {group_id} on the topic '{topic}', strictly adhering to the persona and context provided."



    try:
        response_text = ""
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a precise medical role-playing simulator. Always output valid JSON array."},
                {"role": "user", "content": system_prompt + "\n" + user_prompt}
            ],
            temperature=0.7,
            max_tokens=3000,
        )

        response_text = (response.choices[0].message.content or "").strip()
        #print(f"Raw response:\n{response_text}\n") # Debug

        chat_data = None
        if response_text.startswith("```json"):
            json_str = response_text.split("```json", 1)[1].split("```", 1)[0]
            chat_data = json.loads(json_str)

        elif response_text.startswith("```jsonl"):
            chat_data = []
            jsonl_str = response_text.split("```jsonl", 1)[1].split("```", 1)[0]
            for line in jsonl_str.strip().split('\n'):
                if line.strip():
                    chat_data.append(json.loads(line.strip()))
                    
        elif response_text.startswith("[") and response_text.endswith("]"):
            chat_data = json.loads(response_text)

        elif '\n{' in response_text and not response_text.startswith('['):
            chat_data = []
            for line in response_text.strip().split('\n'):
                if line.strip():
                    try:
                        chat_data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        else:
            chat_data = json.loads(response_text)

        if not isinstance(chat_data, list):
             raise ValueError("Model response was not a JSON array.")

        patient_message_found = False
        for msg in chat_data:
            if msg.get("speaker") == "Patient" and not patient_message_found:
                msg["persona"] = persona
                patient_message_found = True
        return chat_data
        
    except json.JSONDecodeError as e:
        print(f"\nError: Failed to decode JSON from model response for Group {group_id}, topic '{topic}'. Response snippet: {response_text[:100] if 'response_text' in locals() else 'N/A'}...")
        return []
    except Exception as e:
        print(f"\nError generating chat for Group {group_id}, topic '{topic}': {e}")
        return []


def generate_conversations(
    groups_config = settings.DEFAULT_STAGE1_INPUT_DIR,
    patients_per_group: int = settings.DEFAULT_PATIENTS_PER_GROUP,
    output_dir: str = settings.DEFAULT_STAGE1_OUTPUT_DIR,
    model: str = settings.DEFAULT_MODEL,
    context: str = ""
):
    
    try:
        with open(groups_config, 'r') as f:
            groups_config = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in groups config file {groups_config}: {e}")


    timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_output_dir = os.path.join(output_dir, timestamp_str)
    ensure_directory_exists(run_output_dir)

    group_counter = 0
    for group_idx, group_info in enumerate(tqdm(groups_config, desc="Groups")):
        group_id = group_idx + 1
        topic = group_info['topic']
        rules = group_info['rules']
        
        sanitized_topic = sanitize_filename(topic)
        if not sanitized_topic:
            sanitized_topic = f"topic_{group_id}"
        output_file = get_timestamped_path(run_output_dir, f"{sanitized_topic}", "jsonl")

        chat_counter = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for patient_idx in tqdm(range(patients_per_group), desc=f"Patients (Group {group_id})", leave=False):
                chat_data = generate_single_patient_chat_with_persona(group_id, topic, rules, model, context)
                if chat_data:
                    patient_id_in_group = patient_idx + 1
                    global_patient_id_for_file = chat_counter + 1 
                    for utterance in chat_data:
                        utterance['group_id'] = group_id
                        utterance['topic'] = topic
                        utterance['patient_id_in_group'] = patient_id_in_group
                        utterance['global_patient_id'] = global_patient_id_for_file
                        f.write(json.dumps(utterance, ensure_ascii=False) + '\n')
                    chat_counter += 1
        
        group_counter += 1

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Generate synthetic patient focus group chats for multiple groups.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--groups_config", type=str, default=settings.DEFAULT_STAGE1_INPUT_DIR,
                        help="""Path to a JSON file defining groups.
Example file content:
[
  {
    "topic": "dry eye in pregnant women",
    "rules": "Female only, age 18-45, include concerns about treatment safety during pregnancy"
  },
  {
    "topic": "visual function before and after implantation of intraocular lenses including premium pseudoaccommodation lenses",
    "rules": "Mixed genders, age 50-80, include patients with cataracts, varying levels of tech-savviness"
  }
]""")
    parser.add_argument("--patients_per_group", type=int, default=settings.DEFAULT_PATIENTS_PER_GROUP,
                        help=f"Number of patient simulations per group (default: {settings.DEFAULT_PATIENTS_PER_GROUP}).")
    parser.add_argument("--output_dir", type=str, default=settings.DEFAULT_STAGE1_OUTPUT_DIR,
                        help="Output directory for JSON(L) files.")
    parser.add_argument("--model", type=str, default=settings.DEFAULT_MODEL,
                        help=f"Google AI model to use (default: {settings.DEFAULT_MODEL}).")
    parser.add_argument("--context", type=str, default="",
                        help="Optional custom prompt or context to embed into the system prompt for all generated visits.")
    args = parser.parse_args()
         
    if not os.path.exists(args.groups_config):
        raise FileNotFoundError(f"Groups configuration file not found: {args.groups_config}")

    generate_conversations(
        groups_config=args.groups_config,
        patients_per_group=args.patients_per_group,
        output_dir=args.output_dir,
        model=args.model,
        context=args.context
    )




if __name__ == "__main__":
    main()

