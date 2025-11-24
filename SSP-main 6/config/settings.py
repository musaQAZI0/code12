import os
from dotenv import load_dotenv

load_dotenv()

class Settings:

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    DEFAULT_STAGE1_INPUT_DIR: str = "data/stage1_input/input.json"
    DEFAULT_STAGE1_OUTPUT_DIR: str = "data/stage1_output"
    DEFAULT_STAGE2_OUTPUT_DIR: str = "data/stage2_output"
    DEFAULT_STAGE3_OUTPUT_DIR: str = "data/stage3_output"
    DEFAULT_STAGE4_OUTPUT_DIR: str = "data/stage4_output"

    DEFAULT_MODEL: str = "gpt-4o-mini"
    #DEFAULT_NUM_GROUPS: int = 4
    DEFAULT_PATIENTS_PER_GROUP: int = 2

    DEFAULT_EMBEDDING_MODEL: str = 'all-mpnet-base-v2'#transformer
    
    DEFAULT_SPACY_MODEL: str = 'en_core_web_lg'
    DEFAULT_MAX_QUESTIONS_OUTPUT: int = 20
    DEFAULT_QUESTION_RANKING_STRATEGY: str = "diverse_weighted"

    @classmethod
    def validate(cls):
        """Validates essential settings."""
        errors = []
        if not cls.OPENAI_API_KEY:
            errors.append("OPENAI_API_KEY environment variable is not set.")
        return errors

settings = Settings()

#validation on import
validation_errors = settings.validate()
if validation_errors:
    print("WARNING: Configuration Validation Errors:")
    for error in validation_errors:
        print(f"  - {error}")

