"""Regrade a saved, unscored trial on the host without calling the agent."""

import argparse
import asyncio
from pathlib import Path

from venus_harbor.grading import grade_saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A fresh directory for the recovery receipt")
    args = parser.parse_args()
    original = args.trial / "result.json"
    asyncio.run(grade_saved(args.trial / "venus-grader/submission", args.output, original))
    print(args.output / "grading.json")


if __name__ == "__main__":
    main()
