"""Compatibility import; implementation moved to studies.extended_jobs."""
import importlib
import sys
_module = importlib.import_module('assignment.training.planning.sarah.experiments.studies.extended_jobs')
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
