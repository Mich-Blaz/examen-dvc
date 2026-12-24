from pathlib import Path
from pydantic import BaseModel
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class Config(BaseModel):
    path_raw_data: str
    path_preprocessed_data: str
    path_model: str
    path_metrics: str
    bucket_file_url: str
    day_split_traintest: str
    seed: int
    n_fold: int

def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        conf = Config.model_validate(yaml.safe_load(file))
        return conf