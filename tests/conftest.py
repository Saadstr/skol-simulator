import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(scope="session")
def real_data():
    """Real nflverse data (cache or network). Tests that need it are skipped when offline."""
    from src.data_loader import DataUnavailableError, load_data

    try:
        return load_data()
    except DataUnavailableError as exc:  # pragma: no cover - offline
        pytest.skip(f"real data unavailable: {exc}")


@pytest.fixture(scope="session")
def model_bundle(real_data):
    from src.config import MODEL_DIR
    from src.models import ModelBundle

    path = MODEL_DIR / "model_bundle.joblib"
    if not path.exists():
        pytest.skip("trained models not found; run `python -m scripts.train`")
    return ModelBundle.load(path)


@pytest.fixture(scope="session")
def season_ctx(real_data, model_bundle):
    from src.pipeline import build_context

    return build_context(real_data, model_bundle)
