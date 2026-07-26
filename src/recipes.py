"""Классы предметной области для приложения-нутрициолога DSB12.

Модуль содержит только переиспользуемую логику приложения. Точка входа
командной строки находится в модуле :mod:`nutritionist`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent


def normalize_ingredient(value: str) -> str:
    """Вернуть единое представление ингредиента для всех файлов проекта."""

    return " ".join(value.strip().lower().replace("_", " ").split())


@dataclass(frozen=True)
class Prediction:
    """Результат модели и вероятности классов."""

    label: str
    probabilities: dict[str, float]


class RatingPredictor:
    """Загрузить обученную модель и предсказать класс рейтинга."""

    def __init__(self, model_path: Path | str = BASE_DIR / "rating_model.joblib"):
        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
            raise ValueError("the rating model bundle is incomplete")
        self.model = bundle["model"]
        self.features = [normalize_ingredient(item) for item in bundle["features"]]
        if not self.features or len(self.features) != len(set(self.features)):
            raise ValueError("the rating model contains invalid feature names")
        self.feature_set = set(self.features)

    def unknown_ingredients(self, ingredients: Iterable[str]) -> list[str]:
        return sorted(
            {
                item
                for item in map(normalize_ingredient, ingredients)
                if item not in self.feature_set
            }
        )

    def predict(self, ingredients: Iterable[str]) -> Prediction:
        selected = {normalize_ingredient(item) for item in ingredients}
        if not selected:
            raise ValueError("at least one ingredient is required")
        row = pd.DataFrame(0, index=[0], columns=self.features, dtype="int8")
        for ingredient in selected.intersection(self.feature_set):
            row.at[0, ingredient] = 1

        label = str(self.model.predict(row)[0])
        probabilities: dict[str, float] = {}
        if hasattr(self.model, "predict_proba"):
            estimator = self.model
            classes = getattr(estimator, "classes_", None)
            if classes is None and hasattr(estimator, "named_steps"):
                classes = estimator.named_steps["classifier"].classes_
            if classes is not None:
                probabilities = {
                    str(name): float(value)
                    for name, value in zip(classes, estimator.predict_proba(row)[0])
                }
        return Prediction(label=label, probabilities=probabilities)


class NutritionFacts:
    """Прочитать проценты нутриентов и оформить их для ингредиентов."""

    NUTRIENT_LABELS = {
        "protein_pct_dv": "Protein",
        "carbohydrate_pct_dv": "Total Carbohydrate",
        "fat_pct_dv": "Total Fat",
        "fiber_pct_dv": "Dietary Fiber",
        "sodium_pct_dv": "Sodium",
        "calcium_pct_dv": "Calcium",
        "iron_pct_dv": "Iron",
        "potassium_pct_dv": "Potassium",
        "vitamin_c_pct_dv": "Vitamin C",
        "vitamin_d_pct_dv": "Vitamin D",
    }

    def __init__(self, csv_path: Path | str = BASE_DIR / "nutrition_facts.csv"):
        frame = pd.read_csv(csv_path)
        required = {"ingredient", *self.NUTRIENT_LABELS}
        missing_columns = required.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                "nutrition data is missing columns: "
                + ", ".join(sorted(missing_columns))
            )
        frame["ingredient"] = frame["ingredient"].map(normalize_ingredient)
        if frame["ingredient"].duplicated().any():
            raise ValueError("nutrition data contains duplicate ingredients")
        nutrient_columns = list(self.NUTRIENT_LABELS)
        frame[nutrient_columns] = frame[nutrient_columns].apply(
            pd.to_numeric,
            errors="raise",
        )
        if frame[nutrient_columns].isna().any().any():
            raise ValueError("nutrition data contains missing nutrient values")
        self.frame = frame.set_index("ingredient", drop=False)

    def missing_ingredients(self, ingredients: Iterable[str]) -> list[str]:
        known = set(self.frame.index)
        return sorted({item for item in map(normalize_ingredient, ingredients) if item not in known})

    def for_ingredients(self, ingredients: Iterable[str]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for ingredient in dict.fromkeys(map(normalize_ingredient, ingredients)):
            if ingredient not in self.frame.index:
                continue
            row = self.frame.loc[ingredient]
            result[ingredient] = {
                label: float(row.get(column, 0.0))
                for column, label in self.NUTRIENT_LABELS.items()
            }
        return result

    def totals(self, ingredients: Iterable[str]) -> dict[str, float]:
        """Вернуть сумму процентов суточной нормы для группы ингредиентов."""

        result = {label: 0.0 for label in self.NUTRIENT_LABELS.values()}
        for nutrients in self.for_ingredients(ingredients).values():
            for label, value in nutrients.items():
                result[label] += value
        return result

    def format(self, ingredients: Iterable[str]) -> str:
        blocks: list[str] = []
        for ingredient, nutrients in self.for_ingredients(ingredients).items():
            lines = [ingredient.title()]
            lines.extend(
                f"{name} - {round(value):d}% of Daily Value"
                for name, value in nutrients.items()
            )
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)


class SimilarRecipes:
    """Ранжировать рецепты по косинусной близости наборов ингредиентов."""

    def __init__(self, csv_path: Path | str = BASE_DIR / "similar_recipes.csv"):
        frame = pd.read_csv(csv_path).fillna("")
        required = {"title", "rating", "url", "ingredients", "meal_type"}
        missing_columns = required.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                "recipe data is missing columns: "
                + ", ".join(sorted(missing_columns))
            )
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
        frame = frame[
            frame["title"].astype(str).str.strip().ne("")
            & frame["rating"].notna()
            & frame["url"].astype(str).str.startswith(
                "https://www.epicurious.com/recipes/food/views/"
            )
        ].copy()
        frame["ingredient_set"] = frame["ingredients"].map(
            lambda value: {
                normalize_ingredient(item)
                for item in str(value).split("|")
                if normalize_ingredient(item)
            }
        )
        self.frame = frame[frame["ingredient_set"].map(bool)].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError("recipe data contains no usable recipes")

    def find_top(self, ingredients: Iterable[str], limit: int = 3) -> pd.DataFrame:
        selected = {normalize_ingredient(item) for item in ingredients}
        if not selected or limit <= 0:
            return self.frame.iloc[0:0].copy()

        candidates = self.frame.copy()
        candidates["overlap"] = candidates["ingredient_set"].map(
            lambda values: len(selected.intersection(values))
        )
        candidates["coverage"] = candidates["overlap"] / len(selected)
        candidates["jaccard"] = candidates["ingredient_set"].map(
            lambda values: (
                len(selected.intersection(values)) / len(selected.union(values))
                if selected.union(values)
                else 0.0
            )
        )
        candidates["similarity"] = candidates.apply(
            lambda row: row["overlap"]
            / math.sqrt(len(selected) * len(row["ingredient_set"])),
            axis=1,
        )
        minimum_overlap = (
            1
            if len(selected) <= 6
            else max(4, (len(selected) + 1) // 2)
        )
        candidates = candidates[candidates["overlap"] >= minimum_overlap]
        return candidates.sort_values(
            ["similarity", "overlap", "jaccard", "rating"],
            ascending=[False, False, False, False],
        ).head(limit)

    def for_meal(self, meal_type: str) -> pd.DataFrame:
        target = normalize_ingredient(meal_type)
        return self.frame[
            self.frame["meal_type"].map(normalize_ingredient).eq(target)
        ].copy()


class NutritionistApplication:
    """Объединить прогноз, нутриенты, рекомендации и дневное меню."""

    # `wok` — контекстный тег датасета, а не пищевой ингредиент. Он участвует
    # в проверке похожести длинного списка, но не передаётся модели и USDA.
    CONTEXT_TAGS = frozenset({"wok"})

    FORECAST_TEXT = {
        "bad": (
            "You might find it tasty, but in our opinion, it is a bad idea "
            "to have a dish with that list of ingredients."
        ),
        "so-so": (
            "This combination looks so-so: it may work, although a more "
            "balanced set of ingredients would be safer."
        ),
        "great": (
            "This is a great set of ingredients; our model expects a highly "
            "rated dish."
        ),
    }

    def __init__(self) -> None:
        self.predictor = RatingPredictor()
        self.nutrition = NutritionFacts()
        self.recipes = SimilarRecipes()

    def missing_ingredients(self, ingredients: Iterable[str]) -> list[str]:
        model_missing = set(self.predictor.unknown_ingredients(ingredients))
        nutrition_missing = set(self.nutrition.missing_ingredients(ingredients))
        return sorted(
            model_missing.union(nutrition_missing).difference(self.CONTEXT_TAGS)
        )

    def report(self, ingredients: Iterable[str]) -> str:
        normalized = [
            item
            for item in dict.fromkeys(map(normalize_ingredient, ingredients))
            if item
        ]
        if not normalized:
            raise ValueError("at least one ingredient is required")
        missing = self.missing_ingredients(normalized)
        if missing:
            return (
                "The following ingredients are missing in our database: "
                + ", ".join(missing)
                + "."
            )

        model_ingredients = [
            item for item in normalized if item not in self.CONTEXT_TAGS
        ]
        if not model_ingredients:
            raise ValueError("at least one food ingredient is required")

        prediction = self.predictor.predict(model_ingredients)
        sections = [
            "I. OUR FORECAST",
            self.FORECAST_TEXT[prediction.label],
            "II. NUTRITION FACTS",
            self.nutrition.format(normalized),
            "III. TOP-3 SIMILAR RECIPES:",
        ]

        similar = self.recipes.find_top(normalized)
        if similar.empty:
            sections.append("No similar recipes were found for this combination of ingredients.")
        else:
            for _, row in similar.iterrows():
                sections.append(
                    f"- {row['title']}, rating: {float(row['rating']):g}, URL:\n{row['url']}"
                )
        return "\n".join(sections)

    def _menu_pool(
        self,
        meal_type: str,
        rng: random.Random,
        pool_size: int = 24,
    ) -> list[tuple[pd.Series, dict[str, float]]]:
        candidates = self.recipes.for_meal(meal_type)
        prepared: list[tuple[pd.Series, dict[str, float]]] = []
        for _, recipe in candidates.iterrows():
            nutrients = self.nutrition.totals(recipe["ingredient_set"])
            if all(value <= 100.0 for value in nutrients.values()):
                prepared.append((recipe, nutrients))

        if not prepared:
            raise ValueError(f"no nutritionally valid {meal_type} recipes are available")

        prepared.sort(key=lambda item: float(item[0]["rating"]), reverse=True)
        guaranteed = prepared[: min(8, len(prepared))]
        remainder = prepared[len(guaranteed) :]
        sampled = rng.sample(remainder, min(max(pool_size - len(guaranteed), 0), len(remainder)))
        return guaranteed + sampled

    def select_daily_menu(self, seed: int | None = None) -> list[pd.Series]:
        """Выбрать разнообразное меню без превышения 100% суточной нормы."""

        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        pools = [
            self._menu_pool(meal_type, rng)
            for meal_type in ("breakfast", "lunch", "dinner")
        ]

        best_menu: tuple[pd.Series, pd.Series, pd.Series] | None = None
        best_key: tuple[float, float, float] | None = None
        nutrient_labels = list(self.nutrition.NUTRIENT_LABELS.values())
        for combination in product(*pools):
            totals = {
                label: sum(item[1][label] for item in combination)
                for label in nutrient_labels
            }
            if any(value > 100.0 for value in totals.values()):
                continue
            coverage = sum(totals.values())
            rating = sum(float(item[0]["rating"]) for item in combination)
            key = (coverage, rating, rng.random())
            if best_key is None or key > best_key:
                best_key = key
                best_menu = tuple(item[0] for item in combination)

        if best_menu is None:
            raise ValueError("no daily menu can satisfy the nutrient limits")
        return list(best_menu)

    def daily_menu(self, seed: int | None = None) -> str:
        sections: list[str] = []
        menu = self.select_daily_menu(seed=seed)
        for heading, recipe in zip(("BREAKFAST", "LUNCH", "DINNER"), menu):
            ingredients = sorted(recipe["ingredient_set"])
            sections.extend(
                [
                    heading,
                    "---------------------",
                    f"{recipe['title']} (rating: {float(recipe['rating']):g})",
                    "Ingredients:",
                    *[f"- {item}" for item in ingredients],
                    "Nutrients:",
                ]
            )
            totals = self.nutrition.totals(ingredients)
            for label, value in totals.items():
                sections.append(f"- {label.lower()}: {round(value):d}%")
            sections.append(f"URL: {recipe['url']}")
        return "\n".join(sections)
