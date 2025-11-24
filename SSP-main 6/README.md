# SSP - Synthetic Study Participants

## Overview

SSP is a comprehensive tool for generating synthetic patient conversations to simulate focus group discussions in medical research. It creates realistic patient personas and dialogues tailored to specific healthcare topics and demographic rules, then processes these to extract themes and construct surveys.

## Current Implementation

The tool implements a full pipeline:

### Stage 1: Conversation Generation
1. **Persona Creation**:
   - Generates diverse patient profiles with detailed attributes
   - Includes demographics, medical conditions, personality traits, and communication styles
   - Adapts to topic-specific rules (e.g., age ranges, gender restrictions)

2. **Conversation Simulation**:
   - Creates realistic doctor-patient dialogues based on generated personas
   - Maintains consistent character behavior throughout each conversation
   - Produces structured output with speaker turns and metadata

### Stage 2: Theme Extraction & Survey Drafting
1. **NLP Processing**:
   - Splits conversations into sentences using spaCy
   - Generates embeddings using SentenceTransformers
   - Clusters similar patient statements

2. **Survey Question Generation**:
   - Identifies core themes from patient statements
   - Drafts Likert-scale survey questions based on identified themes
   - Ranks questions by relevance and cluster size

### Input/Output
- **Stage 1 Input**: JSON configuration file defining discussion topics and participant rules
- **Stage 1 Output**: JSON(L) files containing simulated conversations
- **Stage 2 Input**: Stage 1 output directory
- **Stage 2 Output**: JSON files containing ranked survey questions
- **Stage 3 Input**: Stage 2 output directory
- **Stage 3 Output**: JSON files containing survey schema, and html files for Jinja2 survey
- **Stage 4 Input**: Stage 3 output directory
- **Stage 4 Output**: JSON and CSV files for the panels, at different intervals and for different topics

## Usage

### Stage 1: Generate Conversations
1. Prepare a configuration file (see example in `data/stage1_input/input.json`)
2. Run the generation script:
   ```
   python -m stages.generate_conversations
   ```

### Stage 2: Extract Themes & Draft Questions
```
python -m stages.extract_rank
```

### Stage 3: Survey construction based on identified themes
```
python -m stages.create_survey
```

### Stage 4: Panel generation for study design
```
python -m stages.panel
```

### Configuration
Key settings can be adjusted in `config/settings.py`:
- API keys for AI services
- Model selections (conversation, embedding, refinement)
- Output directory paths
- Clustering parameters
- Default number of participants per group

## Directory Structure
```
SSP/
├── README.md
├── main.py
├── requirements.txt
├── config/
│   ├── __init__.py
│   └── settings.py
├── data/
│   ├── stage1_input/
│   │   └── input.json
│   ├── stage1_output/
│   └── stage2_output/
├── stages/
│   ├── __init__.py
│   ├── extract_rank.py
│   ├── generate_conversations.py
│   ├── create_survey.py
│   └── panel.py
└── utils/
    ├── __init__.py
    └── helpers.py
```

