import sys
from stages.generate_conversations import generate_conversations
from stages.extract_rank import extract_rank
from stages.create_survey import create_survey
from stages.panel import panel

def run_complete_pipeline():
    """Run all stages of the pipeline sequentially"""
    print("🚀 Starting complete pipeline...\n")
    
    # Stage 1: Generate Conversations
    print("=" * 60)
    print("STAGE 1: Generating Focus Groups")
    print("=" * 60)
    stage1_output = generate_conversations()
    if not stage1_output:
        print("❌ Stage 1 failed")
        return False
    print("✅ Stage 1 completed successfully\n")
    
    # Stage 2: Extract Rank
    print("=" * 60)
    print("STAGE 2: Extracting Themes and Generating Questions")
    print("=" * 60)
    stage2_output = extract_rank()
    if not stage2_output:
        print("❌ Stage 2 failed")
        return False
    print("✅ Stage 2 completed successfully\n")
    
    # Manual review checkpoint
    print("🔍 MANUAL REVIEW CHECKPOINT")
    print("Please check the survey that has been created.")
    print("Review the themes and questions before proceeding to survey creation.")
    _ = input("Once you are ready, press any key to continue: ")
    print()
    
    # Stage 3: Create Survey
    print("=" * 60)
    print("STAGE 3: Building Surveys")
    print("=" * 60)
    stage3_output = create_survey()
    if not stage3_output:
        print("❌ Stage 3 failed")
        return False
    print("✅ Stage 3 completed successfully\n")
    
    # Stage 4: Panel Study
    print("=" * 60)
    print("STAGE 4: Generating Synthetic Patient Panel")
    print("=" * 60)
    try:
        stage4_output = panel()
        if not stage4_output:
            print("❌ Stage 4 failed")
            return False
        print("✅ Stage 4 completed successfully\n")
    except Exception as e:
        print(f"❌ Stage 4 failed with error: {e}")
        return False
    
    print("🎉 Complete pipeline finished successfully!")
    print("All stages completed. Check the output directories for results.")
    return True

def run_stage(stage_number: int):
    """Run a specific stage of the pipeline"""
    stages = {
        1: ("Generating Focus Groups", generate_conversations),
        2: ("Extracting Themes and Generating Questions", extract_rank),
        3: ("Building Surveys", create_survey),
        4: ("Generating Synthetic Patient Panel", panel)
    }
    
    if stage_number not in stages:
        print(f"❌ Invalid stage number. Available stages: {list(stages.keys())}")
        print("Available stages:")
        for num, (name, _) in stages.items():
            print(f"  {num}: {name}")
        return False
    
    stage_name, stage_func = stages[stage_number]
    
    print("=" * 60)
    print(f"STAGE {stage_number}: {stage_name}")
    print("=" * 60)
    
    try:
        output = stage_func()
        if not output:
            print(f"❌ Stage {stage_number} failed")
            return False
        print(f"✅ Stage {stage_number} completed successfully")
        return True
    except Exception as e:
        print(f"❌ Stage {stage_number} failed with error: {e}")
        return False

def show_help():
    """Display help information"""
    print("📋 Pipeline Usage Guide")
    print("=" * 40)
    print()
    print("🔄 Run complete pipeline:")
    print("  python main.py")
    print()
    print("🎯 Run specific stage:")
    print("  python main.py [stage_number]")
    print()
    print("📊 Available stages:")
    print("  1: Generate Focus Groups")
    print("  2: Extract Themes and Generate Questions")
    print("  3: Build Surveys")
    print("  4: Generate Synthetic Patient Panel")
    print()
    print("💡 Examples:")
    print("  python main.py 1    # Run only stage 1")
    print("  python main.py 4    # Run only stage 4")
    print("  python main.py      # Run complete pipeline")
    print()
    print("ℹ️  For help:")
    print("  python main.py --help")
    print("  python main.py -h")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        
        # Help options
        if arg in ['--help', '-h', 'help']:
            show_help()
        
        # Stage number
        else:
            try:
                stage_num = int(arg)
                success = run_stage(stage_num)
                if not success:
                    sys.exit(1)
            except ValueError:
                print("❌ Invalid argument. Expected a stage number (1-4).")
                print()
                show_help()
                sys.exit(1)
    else:
        # Run complete pipeline
        success = run_complete_pipeline()
        if not success:
            sys.exit(1)
