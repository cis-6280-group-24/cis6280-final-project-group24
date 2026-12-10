"""Compatibility import; implementation moved to tests.test_state_timing."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.tests.test_state_timing')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
