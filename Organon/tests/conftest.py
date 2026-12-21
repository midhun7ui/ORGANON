from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "organon.env"

if ENV_FILE.is_file():
    load_dotenv(ENV_FILE, override=False)
