"""Offline tests use a fake transport; no models or Ollama service required."""
import importlib.util
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if importlib.util.find_spec("ollama") is None:
    sys.modules["ollama"] = types.ModuleType("ollama")
