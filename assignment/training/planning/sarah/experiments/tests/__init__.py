"""Unit-test suite and historical tiny-checkpoint helper."""
from .test_core import tiny_checkpoints

def load_tests(loader, tests, pattern):
    return loader.loadTestsFromNames([__name__+'.'+n for n in
        ('test_core','test_extended','test_state_timing','test_artifacts','test_sequential_planning')])
