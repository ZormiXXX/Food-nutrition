#!/usr/bin/env python3
"""Интерфейс командной строки для приложения-нутрициолога DSB12."""

from __future__ import annotations

import sys
from pathlib import Path

from recipes import NutritionistApplication, normalize_ingredient


def parse_ingredients(
    arguments: list[str],
    vocabulary: list[str] | None = None,
) -> list[str]:
    """Разобрать ввод с запятыми и ввод, разделённый оболочкой на аргументы."""

    raw = " ".join(arguments)
    if "," in raw:
        return [
            normalize_ingredient(item)
            for item in raw.split(",")
            if normalize_ingredient(item)
        ]

    known = set(vocabulary or [])
    words = raw.split()
    parsed: list[str] = []
    index = 0
    while index < len(words):
        match = ""
        consumed = 1
        for length in range(min(4, len(words) - index), 0, -1):
            candidate = normalize_ingredient(" ".join(words[index : index + length]))
            if candidate in known:
                match = candidate
                consumed = length
                break
        parsed.append(match or normalize_ingredient(words[index]))
        index += consumed
    return parsed


def usage(program: str) -> str:
    name = Path(program).name
    return (
        f"Usage: {name} ingredient1, ingredient2, ...\n"
        f"       {name} --menu\n"
        f'Example: {name} "milk, honey, jam"'
    )


def main(arguments: list[str] | None = None) -> int:
    try:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")

        args = list(sys.argv[1:] if arguments is None else arguments)
        if not args or args in (["-h"], ["--help"]):
            print(usage(sys.argv[0]))
            return 0 if args else 2

        application = NutritionistApplication()
        if args[0] in {"--menu", "menu"}:
            if len(args) != 1:
                print("Error: --menu does not accept ingredients.", file=sys.stderr)
                return 2
            print(application.daily_menu())
            return 0

        ingredients = parse_ingredients(args, application.predictor.features)
        if not ingredients:
            print("Error: provide at least one ingredient.", file=sys.stderr)
            return 2
        print(application.report(ingredients))
        return 0
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"Application data error: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # Защитная граница CLI: не показываем traceback.
        print(f"Unable to process the request: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
