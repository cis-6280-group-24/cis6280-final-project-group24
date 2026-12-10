"""Compatibility import; implementation moved to core.extended_metrics."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.core.extended_metrics')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
