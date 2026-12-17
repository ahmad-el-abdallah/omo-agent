"""Entry point for `omega` when installed via pip.

Delegates to the original c/omega script which handles all subcommands.
This wrapper exists so `pip install omega-engine` creates a `omega` console
script that works without the user having to add c/ to PATH manually.
"""

import os
import sys
import runpy


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    engine_dir = os.path.join(os.path.dirname(here), "c")
    omega_script = os.path.join(engine_dir, "omega")

    if not os.path.exists(omega_script):
        sys.exit(
            "omega engine directory not found.\n"
            "Install from source: git clone + pip install -e ."
        )

    sys.path.insert(0, engine_dir)
    sys.argv[0] = omega_script
    runpy.run_path(omega_script, run_name="__main__")


if __name__ == "__main__":
    main()
