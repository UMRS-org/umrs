"""``python -m umrs.issuer`` is ``umrs-issuer``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
