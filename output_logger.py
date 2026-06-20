"""
Shared output logging utilities for Pi 5 thesis experiments.
All scripts import this module to save structured results to:
  - pi5_results/<script_name>_<timestamp>.txt   (human-readable)
  - pi5_results/<script_name>_<timestamp>.json   (machine-readable)

Usage:
    from output_logger import ResultLogger
    logger = ResultLogger("simulate_threshold_sweep")
    logger.log("Some output line")
    logger.save_json({"key": "value"})
    logger.finalize()
"""

import os
import json
import sys
import platform
from datetime import datetime


class ResultLogger:
    """Logs experiment output to both console and files."""

    def __init__(self, script_name: str, results_dir: str = None):
        self.script_name = script_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if results_dir is None:
            results_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "pi5_results"
            )
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)

        self.txt_path = os.path.join(
            self.results_dir, f"{script_name}_{self.timestamp}.txt"
        )
        self.json_path = os.path.join(
            self.results_dir, f"{script_name}_{self.timestamp}.json"
        )

        self._txt_file = open(self.txt_path, "w", encoding="utf-8")
        self._json_data = {
            "script": script_name,
            "timestamp": self.timestamp,
            "datetime": datetime.now().isoformat(),
            "platform": {
                "system": platform.system(),
                "node": "anonymized",
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
            "results": {},
        }

        # Write header
        header = (
            f"{'=' * 80}\n"
            f"  Experiment: {script_name}\n"
            f"  Timestamp:  {datetime.now().isoformat()}\n"
            f"  Platform:   {platform.system()} {platform.machine()} (anonymized)\n"
            f"  Python:     {platform.python_version()}\n"
            f"{'=' * 80}\n\n"
        )
        self._txt_file.write(header)
        self._txt_file.flush()

    def log(self, message: str = ""):
        """Print to console AND write to text file."""
        print(message)
        self._txt_file.write(message + "\n")
        self._txt_file.flush()

    def log_section(self, title: str, char: str = "=", width: int = 95):
        """Log a section header."""
        line = char * width
        self.log(f"\n{line}")
        self.log(f"  {title}")
        self.log(f"{line}")

    def log_table_row(self, row: str):
        """Log a pre-formatted table row."""
        self.log(row)

    def set_result(self, key: str, value):
        """Store a result in the JSON data."""
        self._json_data["results"][key] = value

    def save_json(self, extra_data: dict = None):
        """Write the JSON results file."""
        if extra_data:
            self._json_data["results"].update(extra_data)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self._json_data, f, indent=2, default=str)

    def finalize(self):
        """Close the text file and save JSON."""
        # Log repo-relative paths only (absolute paths leak the local username)
        _root = os.path.dirname(os.path.abspath(__file__))
        try:
            _txt_rel = os.path.relpath(self.txt_path, _root)
            _json_rel = os.path.relpath(self.json_path, _root)
        except ValueError:  # different drive on Windows
            _txt_rel, _json_rel = os.path.basename(self.txt_path), os.path.basename(self.json_path)
        self.log(f"\n{'=' * 80}")
        self.log(f"  Results saved to:")
        self.log(f"    TXT: {_txt_rel}")
        self.log(f"    JSON: {_json_rel}")
        self.log(f"{'=' * 80}")

        self.save_json()
        self._txt_file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finalize()
        return False
