"""Tests for Pareto frontier multi-objective nutrition-vs-deviation optimization."""

from __future__ import annotations

from nutri_optimize.optimizer.recipe_optimizer import DietaryGoal, RecipeOptimizer


def test_pareto_frontier_returns_feasible_tradeoff_curve() -> None:
    opt = RecipeOptimizer()
    recipe = {"chicken breast": 200.0, "brown rice cooked": 150.0, "broccoli": 100.0, "olive oil": 15.0}
    frontier = opt.compute_pareto_frontier(recipe, goal=DietaryGoal.HEART_HEALTH, n_points=5)
    assert len(frontier) == 5
    assert all(p["calories_kcal"] > 0 for p in frontier)
    assert frontier[-1]["nutrition_weight"] > frontier[0]["nutrition_weight"]
