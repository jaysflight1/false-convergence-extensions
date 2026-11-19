"""Load exact archived analysis helpers without invoking their CLI entrypoints."""
import importlib.util
import sys
from .recover import ROOT, plain_load


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src/probing" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


nested = load("fully_nested_probe_selection", "fully_nested_probe_selection.py")
nested.safe_pickle_load = plain_load
temporal = load("archived_temporal", "fully_nested_round0_terminal.py")
