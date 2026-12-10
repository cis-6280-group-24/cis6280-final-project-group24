"""Compatibility import; implementation moved to studies.smoke_fixture."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.studies.smoke_fixture')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
