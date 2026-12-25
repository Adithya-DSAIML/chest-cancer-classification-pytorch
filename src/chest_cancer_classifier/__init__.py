from pathlib import Path
import sys
import logging

logging_str = "[%(asctime)s: %(levelname)s: %(module)s: %(message)s]"

log_dir = Path('logs')
log_dir.mkdir(exist_ok=True, parents=True)
log_filepath = log_dir / "running_logs.log"

logging.basicConfig(
    level=logging.INFO,
    format=logging_str,
    handlers=[
        logging.FileHandler(log_filepath, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("chest_cancer_classifier_logger")