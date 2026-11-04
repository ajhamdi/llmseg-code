#!/usr/bin/env python3
"""Command line entry point; same as the ``llmseg`` command (see llmseg/pipeline.py)."""
import sys

from llmseg.pipeline import main

if __name__ == "__main__":
    sys.exit(main())
