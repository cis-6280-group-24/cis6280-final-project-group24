"""Compatibility import; implementation moved to core.continuation."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.core.continuation')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
