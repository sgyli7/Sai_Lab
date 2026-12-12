"""Run the exact archived trainer source that produced a saved checkpoint."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

from .plant import OUTPUT, digest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    options, arguments = parser.parse_known_args()
    path = options.trainer.resolve(strict=True)
    if not path.is_relative_to(OUTPUT) or path.name != "learn.py" or digest(path) != options.sha256:
        raise ValueError("Trainer source differs from its archived identity")
    name = f"{__package__}._archived_learner"
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    sys.argv = [str(path), *arguments]
    module.main()


if __name__ == "__main__":
    main()
