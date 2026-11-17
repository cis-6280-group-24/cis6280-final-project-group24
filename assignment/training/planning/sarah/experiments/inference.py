"""Compatibility import; implementation moved to core.inference."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.core.inference')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
