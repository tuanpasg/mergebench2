#!/usr/bin/env python3
"""Compatibility entry point for E1; use wudi_e1_analysis.py for new runs."""
from wudi_analysis_common import *  # noqa: F401,F403 - preserve legacy helper imports
from wudi_e1_analysis import *  # noqa: F401,F403 - preserve legacy E1 imports


if __name__ == "__main__":
    raise SystemExit(main())
