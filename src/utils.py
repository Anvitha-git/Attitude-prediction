import os
import io
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def download_csv_from_url(url: str) -> pd.DataFrame:
    """
    Download a CSV from a given URL and return as DataFrame.
    Expects a CSV with at least a 'text' and optional 'label' column.
    """
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def get_env_data_url() -> str | None:
    """Return DATA_URL if set in environment, else None."""
    return os.environ.get('DATA_URL')
