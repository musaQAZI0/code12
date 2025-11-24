from jinja2 import Environment, FileSystemLoader
from config.settings import settings
from utils.helpers import *


def render_survey(survey_data: Dict[str, Any], template_dir: str) -> str:
    env = Environment(loader=FileSystemLoader('.', followlinks=True))
    
    try:
        template_content = """<!DOCTYPE html>
<html>
<head>
    <title>{{ survey.title }}</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; background-color: #f5f5f5; }
        .survey-container { background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        .survey-header { text-align: center; margin-bottom: 30px; }
        .question { margin-bottom: 25px; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background-color: #fafafa; }
        .question-text { font-weight: bold; margin-bottom: 15px; font-size: 16px; }
        .likert-scale { display: flex; justify-content: space-between; margin-top: 15px; }
        .likert-option { text-align: center; flex: 1; }
        .likert-label { font-size: 12px; margin-top: 8px; color: #666; }
        input[type="radio"] { transform: scale(1.3); margin: 0 auto; display: block; }
        .submit-btn { padding: 12px 30px; font-size: 16px; background-color: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }
        .submit-btn:hover { background-color: #0056b3; }
        h1 { color: #333; }
        p { color: #666; text-align: center; }
    </style>
</head>
<body>
    <div class="survey-container">
        <div class="survey-header">
            <h1>{{ survey.title }}</h1>
            <p>{{ survey.description }}</p>
        </div>
        
        <form id="survey-form">
            {% for question in survey.questions %}
            <div class="question">
                <div class="question-text">{{ loop.index }}. {{ question.question }}</div>
                <div class="likert-scale">
                    <div class="likert-option">
                        <input type="radio" name="q{{ loop.index }}" value="1" id="q{{ loop.index }}_1" required>
                        <div class="likert-label">1<br>Never</div>
                    </div>
                    <div class="likert-option">
                        <input type="radio" name="q{{ loop.index }}" value="2" id="q{{ loop.index }}_2">
                        <div class="likert-label">2<br>Rarely</div>
                    </div>
                    <div class="likert-option">
                        <input type="radio" name="q{{ loop.index }}" value="3" id="q{{ loop.index }}_3">
                        <div class="likert-label">3<br>Sometimes</div>
                    </div>
                    <div class="likert-option">
                        <input type="radio" name="q{{ loop.index }}" value="4" id="q{{ loop.index }}_4">
                        <div class="likert-label">4<br>Often</div>
                    </div>
                    <div class="likert-option">
                        <input type="radio" name="q{{ loop.index }}" value="5" id="q{{ loop.index }}_5">
                        <div class="likert-label">5<br>Always</div>
                    </div>
                </div>
            </div>
            {% endfor %}
            
            <div style="text-align: center; margin-top: 30px;">
                <button type="submit" class="submit-btn">Submit Survey</button>
            </div>
        </form>
    </div>
    
    <script>
        document.getElementById('survey-form').addEventListener('submit', function(e) {
            e.preventDefault();
            alert('Survey submitted successfully!');
            // In a real application, you would send the data to a server here
        });
    </script>
</body>
</html>"""
        template = env.from_string(template_content)
    except Exception as e:
        print(f"Error creating template: {e}")
        template_content = """<!DOCTYPE html>
<html>
<head>
    <title>{{ survey.title }}</title>
</head>
<body>
    <h1>{{ survey.title }}</h1>
    <p>{{ survey.description }}</p>
    
    <form id="survey-form">
        {% for question in survey.questions %}
        <div>
            <h3>{{ loop.index }}. {{ question.question }}</h3>
            <input type="radio" name="q{{ loop.index }}" value="1" id="q{{ loop.index }}_1"> 1 - Never<br>
            <input type="radio" name="q{{ loop.index }}" value="2" id="q{{ loop.index }}_2"> 2 - Rarely<br>
            <input type="radio" name="q{{ loop.index }}" value="3" id="q{{ loop.index }}_3"> 3 - Sometimes<br>
            <input type="radio" name="q{{ loop.index }}" value="4" id="q{{ loop.index }}_4"> 4 - Often<br>
            <input type="radio" name="q{{ loop.index }}" value="5" id="q{{ loop.index }}_5"> 5 - Always<br>
        </div>
        {% endfor %}
        
        <button type="submit">Submit Survey</button>
    </form>
</body>
</html>"""
        template = env.from_string(template_content)
    
    return template.render(survey=survey_data)


def create_survey(
    input_path: str = settings.DEFAULT_STAGE2_OUTPUT_DIR,
    output_dir: str = settings.DEFAULT_STAGE3_OUTPUT_DIR,
    template_dir: str = "templates"
) -> str:
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join(output_dir, timestamp)
    ensure_directory_exists(output_folder)
    
    try:
        latest_stage2_folder = find_latest_data_folder(input_path)
        print(f"Using questions from: {latest_stage2_folder}")
    except Exception as e:
        print(f"Error finding stage 2 data: {e}")
        return None
    
    survey_files = []
    
    for filename in os.listdir(latest_stage2_folder):
        if filename.endswith('.json'):
            filepath = os.path.join(latest_stage2_folder, filename)
            
            questions_data = load_json_safe(filepath, [])
            if not questions_data:
                continue
            
            topic = questions_data[0].get('topic')
            
            survey_schema = {
                "title": f"{topic.replace('_', ' ').title()} Survey",
                "description": f"Survey to assess {topic.replace('_', ' ')}",
                "questions": questions_data,
                "topic": topic,
                "created_at": timestamp
            }
            
            schema_filename = f"{topic}_survey_schema_{timestamp}.json"
            schema_filepath = os.path.join(output_folder, schema_filename)
            save_json_safe(survey_schema, schema_filepath)
            
            html_content = render_survey(survey_schema, template_dir)
            
            html_filename = f"{topic}_survey_{timestamp}.html"
            html_filepath = os.path.join(output_folder, html_filename)
            
            with open(html_filepath, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            survey_files.append({
                "topic": topic,
                "schema": schema_filepath,
                "html": html_filepath
            })
    return True

if __name__ == "__main__":
    create_survey()
