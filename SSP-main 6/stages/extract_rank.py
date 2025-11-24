import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from tqdm import tqdm
from config.settings import settings
from utils.helpers import *

client = OpenAI(api_key=settings.OPENAI_API_KEY)

def rank_questions(questions: List[Dict], max_questions: int) -> List[Dict]:
    if len(questions) <= max_questions:
        return questions
    
    question_texts = [q['question'] for q in questions]
    model = SentenceTransformer(settings.DEFAULT_EMBEDDING_MODEL)
    embeddings = model.encode(question_texts)
    similarity_matrix = cosine_similarity(embeddings)
    selected_indices = []
    remaining_indices = list(range(len(questions)))
    selected_indices.append(0)
    remaining_indices.remove(0)
    
    while len(selected_indices) < max_questions and remaining_indices:
        max_min_distance = -1
        best_index = remaining_indices[0]
        
        for idx in remaining_indices:
            min_distance = float('inf')
            for selected_idx in selected_indices:
                distance = 1 - similarity_matrix[idx][selected_idx]
                if distance < min_distance:
                    min_distance = distance
            
            if min_distance > max_min_distance:
                max_min_distance = min_distance
                best_index = idx
        
        selected_indices.append(best_index)
        remaining_indices.remove(best_index)
    
    ranked_questions = [questions[i] for i in selected_indices]
    return ranked_questions

def extract_rank(
    input_path: str = None,
    output_dir: str = None,
    max_questions_per_topic: int = settings.DEFAULT_MAX_QUESTIONS_OUTPUT
) -> str:
    
    if input_path is None:
        input_path = settings.DEFAULT_STAGE1_OUTPUT_DIR
    
    if output_dir is None:
        output_dir = settings.DEFAULT_STAGE2_OUTPUT_DIR
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join(output_dir, timestamp)
    ensure_directory_exists(output_folder)
    
    try:
        latest_stage1_folder = find_latest_data_folder(input_path)
        print(f"Using data from: {latest_stage1_folder}")
        patient_data = load_stage1_data(latest_stage1_folder)
    except Exception as e:
        print(f"Error loading stage 1 data: {e}")
        return None
    
    topics = {}
    for item in patient_data:
        topic = item.get('topic', 'unknown')
        if topic not in topics:
            topics[topic] = []
        topics[topic].append(item['text'])
    
    topic_files = []
    for topic, texts in tqdm(topics.items(), desc="Generating questions by topic"):
        combined_texts = "\n".join(f"- {text}" for text in texts[:30])
        
        research_prompt = f"""You are a medical expert and survey designer. Based on these patient-reported experiences about {topic}, research the underlying condition to identify early signs, behavioral indicators, or self-reported symptoms.

Patient Experiences:
{combined_texts}

Generate {max_questions_per_topic * 2} HIGH-QUALITY diagnostic survey questions that:
- Are NOT explicitly about the condition (do not mention "{topic}" directly)
- Are based on early indicators, behavioral patterns, or indirect symptoms
- Can be answered on a Likert scale (1=Never to 5=Always)
- Are phrased in simple, patient-friendly language
- Each question should help DIAGNOSE or ASSESS the condition INDIRECTLY
- Focus on symptoms, behaviors, daily impacts, and coping mechanisms
- Avoid leading questions or medical jargon
- Make questions specific and actionable

Examples of good question patterns:
- "How often do you feel [specific sensation] when [specific situation]?"
- "How much does [activity] affect your [body part/system]?"
- "How frequently do you need to [coping behavior] during the day?"

Return ONLY a JSON array of objects with this EXACT structure:
[
  {{
    "question": "The survey question in plain language",
    "type": "Likert5",
    "research_basis": "What clinical knowledge or evidence supports this question",
    "rationale": "How this question helps diagnose or assess the condition indirectly",
    "topic": "{topic}"
  }}
]

CRITICAL: Return ONLY the JSON array, nothing else. No explanations, no markdown, no extra text.""" 
        
        try:
            response = client.chat.completions.create(
                model=settings.DEFAULT_MODEL,
                messages=[
                    {"role": "system", "content": "You are a medical expert and survey designer. You create high-quality, diagnostic survey questions based on patient experiences."},
                    {"role": "user", "content": research_prompt}
                ],
                temperature=0.4,
                response_format={"type": "json_object"}
            )
            
            questions_data = json.loads(response.choices[0].message.content)
            
            if isinstance(questions_data, dict) and "questions" in questions_data:
                questions_data = questions_data["questions"]
            
            if isinstance(questions_data, list):
                ranked_questions = rank_questions(questions_data, max_questions_per_topic)
                topic_filename = f"{topic.replace(' ', '_').lower()}_{timestamp}.json"
                topic_filepath = os.path.join(output_folder, topic_filename)
                save_json_safe(ranked_questions, topic_filepath)
                topic_files.append(topic_filepath)
            else:
                print(f"Unexpected response format for topic {topic}: {type(questions_data)}")
                print(f"Response content: {response.choices[0].message.content}")
                
        except Exception as e:
            print(f"Error generating questions for topic {topic}: {e}")
            continue
            
    return True

if __name__ == "__main__":
    extract_rank()
