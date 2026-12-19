import logging
from pathlib import Path

from src.api import create_app
from src.config import Settings

BASE_DIR = Path(__file__).resolve().parent
settings = Settings.from_env(BASE_DIR)
logging.basicConfig(level=settings.log_level, format="%(asctime)s - %(levelname)s - %(message)s")
app = create_app(settings)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, timeout_keep_alive=30)
