"""Compatibility import; implementation moved to studies.timing_states."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.studies.timing_states')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
