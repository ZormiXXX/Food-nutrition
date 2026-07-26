from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
from sklearn.exceptions import InconsistentVersionWarning


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from nutritionist import parse_ingredients
from recipes import NutritionistApplication, normalize_ingredient


@pytest.fixture(scope="session")
def application() -> NutritionistApplication:
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        warnings.filterwarnings(
            "ignore",
            message="Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
        )
        return NutritionistApplication()


def test_normalization_and_cli_parsing() -> None:
    assert normalize_ingredient("  Chile_Pepper ") == "chile pepper"
    assert parse_ingredients(
        ["bread", "avocado", "cheese", "garlic"],
        ["bread", "avocado", "cheese", "garlic"],
    ) == ["bread", "avocado", "cheese", "garlic"]
    assert parse_ingredients(["milk,", "honey,", "jam"]) == [
        "milk",
        "honey",
        "jam",
    ]


def test_artifacts_cover_the_same_real_ingredients(
    application: NutritionistApplication,
) -> None:
    model_features = set(application.predictor.features)
    nutrition_features = set(application.nutrition.frame.index)
    assert model_features == nutrition_features
    assert {"milk", "jam"}.issubset(model_features)
    assert "wok" not in model_features
    assert not application.nutrition.frame["source"].str.contains(
        "fallback",
        case=False,
    ).any()


def test_recipe_urls_are_collected_not_guessed() -> None:
    frame = pd.read_csv(SRC / "similar_recipes.csv")
    assert frame["url"].str.startswith(
        "https://www.epicurious.com/recipes/food/views/"
    ).all()
    assert not frame["url"].duplicated().any()
    assert {"breakfast", "lunch", "dinner"}.issubset(set(frame["meal_type"]))


def test_report_has_nutrition_and_three_recipes(
    application: NutritionistApplication,
) -> None:
    report = application.report(["milk", "honey", "jam"])
    assert "I. OUR FORECAST" in report
    assert "II. NUTRITION FACTS" in report
    assert "III. TOP-3 SIMILAR RECIPES:" in report
    assert report.count("% of Daily Value") == 30
    assert report.count("https://") == 3


def test_unknown_ingredients_are_reported_together(
    application: NutritionistApplication,
) -> None:
    report = application.report(["a", "b", "c", "garlic"])
    assert report == "The following ingredients are missing in our database: a, b, c."


def test_long_checklist_input_has_no_misleading_recipes(
    application: NutritionistApplication,
) -> None:
    report = application.report(
        [
            "bread",
            "avocado",
            "cheese",
            "garlic",
            "saffron",
            "gin",
            "chile pepper",
            "banana",
            "vodka",
            "wok",
            "yogurt",
            "zucchini",
        ]
    )
    assert "missing in our database" not in report
    assert "No similar recipes were found" in report


def test_seeded_menu_respects_meals_and_daily_limits(
    application: NutritionistApplication,
) -> None:
    menu = application.select_daily_menu(seed=42)
    assert [recipe["meal_type"] for recipe in menu] == [
        "breakfast",
        "lunch",
        "dinner",
    ]

    totals = {
        label: 0.0
        for label in application.nutrition.NUTRIENT_LABELS.values()
    }
    for recipe in menu:
        for label, value in application.nutrition.totals(
            recipe["ingredient_set"]
        ).items():
            totals[label] += value
    assert all(value <= 100.0 for value in totals.values())


def test_cli_handles_help_errors_and_success() -> None:
    help_result = subprocess.run(
        [sys.executable, str(SRC / "nutritionist.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "Usage:" in help_result.stdout

    error_result = subprocess.run(
        [sys.executable, str(SRC / "nutritionist.py"), "--menu", "garlic"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert error_result.returncode == 2
    assert "does not accept ingredients" in error_result.stderr

    success_result = subprocess.run(
        [sys.executable, str(SRC / "nutritionist.py"), "bread, avocado"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert success_result.returncode == 0
    assert "Traceback" not in success_result.stdout + success_result.stderr


def test_notebook_is_fully_executed_without_errors() -> None:
    notebook = json.loads((SRC / "recipes.ipynb").read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    assert all(cell.get("execution_count") is not None for cell in code_cells)
    assert not any(
        output.get("output_type") == "error"
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
    rendered_outputs = "\n".join(
        "".join(output.get("text", []))
        + "".join(
            output.get("data", {}).get("text/plain", [])
        )
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
    assert "CV precision(great)" in rendered_outputs
    assert "NaN" not in rendered_outputs
