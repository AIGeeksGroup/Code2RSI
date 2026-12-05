from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.output_layout import (DEFAULT_OUTPUT_ROOT, add_output_options, component,
                                  new_id, output_directory, rsi_directory)
