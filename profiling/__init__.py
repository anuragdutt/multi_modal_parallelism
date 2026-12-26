"""TP vs SSM/gate-split profiling with AIPerf, reproducing Hazem Masarani's methodology.

Launch order (one process at a time, see profiling/README.md):
  python -m profiling.sweep --model <id>            # server per layout, AIPerf over the concurrency levels
  python -m profiling.cache_slots --model <id> --layout <layout>
  python -m profiling.analyze --run-tag <tag>
"""
