from pathlib import Path
import subprocess
import sys


def main() -> None:
    """Launch the project's Streamlit interface from the source checkout."""
    app_path = Path(__file__).resolve().parents[2] / "main.py"
    if not app_path.is_file():
        raise FileNotFoundError(
            "The Streamlit app is not present beside the installed package. "
            "Run this command from the project checkout."
        )

    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(app_path)],
            cwd=app_path.parent,
        )
    )
