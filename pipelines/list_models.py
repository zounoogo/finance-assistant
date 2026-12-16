"""Print the models the configured LLM backend can use (checkpoint A). Never prints the key."""

import argparse
import sys

from fa.llm import LLMError, list_models
from fa.settings import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="gemini", choices=["gemini", "ollama"])
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    try:
        names = list_models(Settings(profile="local", llm={"backend": args.backend}))
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("\n".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
