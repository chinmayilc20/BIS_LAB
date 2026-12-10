import numpy as np

FOODS = [
    ("Cooked Rice (1 cup)", 8, 195, 4.0, 43.0, 0.4, 4),
    ("Chapati (1 piece)", 6, 120, 3.5, 20.0, 3.0, 6),
    ("Toor Dal (1 katori)", 14, 170, 9.0, 25.0, 4.0, 3),
    ("Toned Milk (250 ml)", 15, 145, 8.0, 12.0, 7.5, 3),
    ("Boiled Egg (1)", 7, 78, 6.3, 0.6, 5.3, 4),
    ("Paneer (100 g)", 45, 265, 18.0, 1.2, 21.0, 2),
    ("Banana (1)", 6, 105, 1.3, 27.0, 0.4, 3),
    ("Curd (1 cup)", 15, 120, 6.5, 9.0, 6.5, 2),
    ("Peanuts (30 g)", 5, 170, 7.5, 5.0, 14.5, 3),
    ("Oats (40 g)", 10, 150, 5.3, 27.0, 2.6, 2),
    ("Chicken Curry (100 g)", 35, 165, 31.0, 0.0, 3.6, 2),
    ("Veg Sabzi (1 cup)", 15, 110, 3.0, 12.0, 6.0, 3),
]
NAMES = [food[0] for food in FOODS]
COST = np.array([food[1] for food in FOODS], dtype=float)
NUTRIENTS = np.array([food[2:6] for food in FOODS], dtype=float)
MAX_SERVINGS = np.array([food[6] for food in FOODS], dtype=float)
NUTRIENT_NAMES = ["Calories (kcal)", "Protein (g)", "Carbs (g)", "Fats (g)"]
LOWER = np.array([2000, 60, 250, 45], dtype=float)
UPPER = np.array([2500, 120, 350, 75], dtype=float)
VEG_INDEX = NAMES.index("Veg Sabzi (1 cup)")

NUM_PARTICLES = 40
NUM_ITERATIONS = 300
COGNITIVE = 1.6
SOCIAL = 1.6
STAGNATION_LIMIT = 15


def to_servings(position):
    return np.clip(np.rint(position), 0, MAX_SERVINGS)


def violation(servings):
    totals = servings @ NUTRIENTS
    shortfall = np.maximum(LOWER - totals, 0) / LOWER
    excess = np.maximum(totals - UPPER, 0) / UPPER
    return shortfall.sum() + excess.sum() + max(1 - servings[VEG_INDEX], 0)


def fitness(position):
    servings = to_servings(position)
    return servings @ COST + 5000 * violation(servings)


def particle_swarm_optimization():
    rng = np.random.default_rng(1)
    dims = len(FOODS)
    max_velocity = 0.25 * MAX_SERVINGS
    positions = rng.uniform(0, MAX_SERVINGS, (NUM_PARTICLES, dims))
    velocities = rng.uniform(-max_velocity, max_velocity, (NUM_PARTICLES, dims))
    personal_best = positions.copy()
    personal_best_fitness = np.array([fitness(p) for p in positions])
    global_best = personal_best[np.argmin(personal_best_fitness)].copy()
    stagnation = np.zeros(NUM_PARTICLES, dtype=int)
    for iteration in range(NUM_ITERATIONS):
        inertia = 0.9 - 0.5 * iteration / NUM_ITERATIONS
        r1 = rng.random((NUM_PARTICLES, dims))
        r2 = rng.random((NUM_PARTICLES, dims))
        velocities = (
            inertia * velocities
            + COGNITIVE * r1 * (personal_best - positions)
            + SOCIAL * r2 * (global_best - positions)
        )
        velocities = np.clip(velocities, -max_velocity, max_velocity)
        positions = np.clip(positions + velocities, 0, MAX_SERVINGS)
        current = np.array([fitness(p) for p in positions])
        improved = current < personal_best_fitness
        personal_best[improved] = positions[improved]
        personal_best_fitness[improved] = current[improved]
        stagnation = np.where(improved, 0, stagnation + 1)
        stuck = stagnation >= STAGNATION_LIMIT
        positions[stuck] = rng.uniform(0, MAX_SERVINGS, (stuck.sum(), dims))
        stagnation[stuck] = 0
        global_best = personal_best[np.argmin(personal_best_fitness)].copy()
    return to_servings(global_best)


best = particle_swarm_optimization()
totals = best @ NUTRIENTS
typical_diet = np.array([3, 5, 2, 1, 1, 0, 1, 1, 0, 0, 0, 1], dtype=float)

print("PARTICLE SWARM OPTIMIZATION - DAILY DIET COST")
print("-" * 45)
print(f"{'Food Item':<24}{'Qty':>4}{'Cost (Rs)':>11}")
for index in np.flatnonzero(best):
    print(f"{NAMES[index]:<24}{best[index]:>4.0f}{best[index] * COST[index]:>11.2f}")
print("-" * 45)
print(f"{'Total daily cost':<28}{best @ COST:>11.2f}")
print("\nNutrition check:")
for name, value, low, high in zip(NUTRIENT_NAMES, totals, LOWER, UPPER):
    status = "OK" if low <= value <= high else "NOT MET"
    needed = f"(need {low:.0f}-{high:.0f})"
    print(f"  {name:<16}: {value:7.1f}  {needed:<18}{status}")
print(f"\nTypical diet cost : Rs {typical_diet @ COST:.2f}")
print(f"PSO diet cost     : Rs {best @ COST:.2f}")
print(f"Daily saving      : Rs {typical_diet @ COST - best @ COST:.2f}")
