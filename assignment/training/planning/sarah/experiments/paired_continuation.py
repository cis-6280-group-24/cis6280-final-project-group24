"""Compatibility import; implementation moved to studies.paired_continuation."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.studies.paired_continuation')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
