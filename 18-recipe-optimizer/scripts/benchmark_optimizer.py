"""Reproducible Pareto Frontier & Dietary Restriction Substitution Benchmark for NutriOptimize."""

from __future__ import annotations

import json
import time
from pathlib import Path

from nutri_optimize.optimizer.recipe_optimizer import (
    DietaryGoal,
    DietaryRestriction,
    RecipeOptimizer,
)


def main() -> None:
    t0 = time.perf_counter()
    opt = RecipeOptimizer()
    base_recipe = {
        "chicken breast": 200.0,
        "brown rice cooked": 180.0,
        "broccoli": 120.0,
        "olive oil": 15.0,
        "parmesan": 25.0,
    }

    pareto = opt.compute_pareto_frontier(base_recipe, goal=DietaryGoal.HEART_HEALTH, n_points=5)

    goal_eval = {}
    for goal in (DietaryGoal.BALANCED, DietaryGoal.HEART_HEALTH, DietaryGoal.WEIGHT_LOSS, DietaryGoal.MUSCLE_GAIN):
        res = opt.optimize_recipe(base_recipe, goal=goal)
        goal_eval[goal.value] = {
            "success": res.success,
            "orig_completeness": round(res.original_completeness, 2),
            "opt_completeness": round(res.optimized_completeness, 2),
            "calories_change_pct": round(res.calories_change_pct, 2),
        }

    # Dietary restriction swap coverage
    vegan_res = opt.optimize_recipe(base_recipe, restrictions=[DietaryRestriction.VEGAN])
    gf_res = opt.optimize_recipe(
        {"pasta cooked": 200.0, "tomato sauce": 150.0, "parmesan": 30.0},
        restrictions=[DietaryRestriction.GLUTEN_FREE],
    )

    output = {
        "goals_evaluated": goal_eval,
        "heart_health_pareto_frontier": pareto,
        "dietary_substitutions": {
            "vegan_swaps_suggested": len(vegan_res.substitutions),
            "gluten_free_swaps_suggested": len(gf_res.substitutions),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
