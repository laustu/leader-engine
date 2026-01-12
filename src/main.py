import argparse
import sys
import os

# 添加项目根目录到 sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.daily_pipeline import DailyPipeline
from src.utils.logger import log

def main():
    parser = argparse.ArgumentParser(description="AI Stock Leader Engine")
    parser.add_argument('--mode', type=str, required=True, 
                        choices=['data_fetch', 'train', 'predict', 'daily_run'],
                        help='Execution mode')
    parser.add_argument('--date', type=str, help='Target date (YYYYMMDD)')
    
    args = parser.parse_args()
    
    pipeline = DailyPipeline()
    
    try:
        if args.mode == 'daily_run':
            pipeline.run(args.date)
        elif args.mode == 'data_fetch':
            log.info("Data fetch mode selected (implemented in pipeline run)")
            # 可以在这里单独调用 data_fetcher
        elif args.mode == 'train':
            log.info("Training mode selected (placeholder)")
        elif args.mode == 'predict':
            log.info("Prediction mode selected (placeholder)")
    except Exception as e:
        log.error(f"Execution failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
