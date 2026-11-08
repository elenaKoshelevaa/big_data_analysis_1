import yaml
import os

def load_config(path="configs/configuration.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл конфигурации не найден по пути: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config