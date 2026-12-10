import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

FEATURE_NAMES = [
    "Attendance",
    "Internal Marks",
    "Assignment Score",
    "Previous SGPA",
    "Study Hours",
    "Participation",
    "Commute Distance",
    "Screen Time",
    "Hostel Resident",
    "Siblings",
    "Extracurricular",
]
POPULATION_SIZE = 30
GENERATIONS = 40
CROSSOVER_RATE = 0.85
MUTATION_RATE = 1.0 / len(FEATURE_NAMES)
FEATURE_PENALTY = 0.005


def build_student_dataset(num_students=150):
    rng = np.random.default_rng(2026)
    attendance = rng.uniform(55, 100, num_students)
    internal = np.clip(0.35 * attendance + rng.normal(10, 5, num_students), 10, 50)
    assignment = np.clip(rng.normal(14, 3, num_students), 5, 20)
    previous_sgpa = np.clip(rng.normal(7.4, 1.0, num_students), 5, 10)
    study_hours = np.clip(rng.normal(3, 1.2, num_students), 0, 7)
    participation = rng.integers(1, 11, num_students).astype(float)
    commute = rng.uniform(1, 30, num_students)
    screen_time = np.clip(rng.normal(4, 1.5, num_students), 0.5, 9)
    hostel = rng.integers(0, 2, num_students).astype(float)
    siblings = rng.integers(0, 4, num_students).astype(float)
    extracurricular = rng.uniform(0, 8, num_students)
    final_score = (
        0.22 * attendance
        + 0.55 * internal
        + 0.60 * assignment
        + 3.20 * previous_sgpa
        + 2.40 * study_hours
        + 0.60 * participation
        - 1.30 * screen_time
        - 6.0
        + rng.normal(0, 3.5, num_students)
    )
    features = np.column_stack(
        [
            attendance,
            internal,
            assignment,
            previous_sgpa,
            study_hours,
            participation,
            commute,
            screen_time,
            hostel,
            siblings,
            extracurricular,
        ]
    )
    return features, np.clip(final_score, 0, 100)


def make_model():
    return make_pipeline(StandardScaler(), LinearRegression())


def fitness(chromosome, x_train, y_train, cache):
    key = tuple(chromosome)
    if key not in cache:
        if chromosome.sum() == 0:
            cache[key] = -1.0
        else:
            selected = np.flatnonzero(chromosome)
            folds = KFold(n_splits=5, shuffle=True, random_state=0)
            r2 = cross_val_score(
                make_model(), x_train[:, selected], y_train, cv=folds, scoring="r2"
            ).mean()
            cache[key] = r2 - FEATURE_PENALTY * chromosome.sum()
    return cache[key]


def tournament_select(population, scores, rng):
    contenders = rng.choice(len(population), 3, replace=False)
    return population[contenders[np.argmax(scores[contenders])]].copy()


def crossover(parent_a, parent_b, rng):
    if rng.random() < CROSSOVER_RATE:
        point = rng.integers(1, len(parent_a))
        return (
            np.concatenate([parent_a[:point], parent_b[point:]]),
            np.concatenate([parent_b[:point], parent_a[point:]]),
        )
    return parent_a.copy(), parent_b.copy()


def mutate(chromosome, rng):
    flip = rng.random(len(chromosome)) < MUTATION_RATE
    chromosome[flip] = 1 - chromosome[flip]
    if chromosome.sum() == 0:
        chromosome[rng.integers(len(chromosome))] = 1
    return chromosome


def genetic_algorithm(x_train, y_train):
    rng = np.random.default_rng(7)
    cache = {}
    population = rng.integers(0, 2, (POPULATION_SIZE, len(FEATURE_NAMES)))
    for _ in range(GENERATIONS):
        scores = np.array([fitness(c, x_train, y_train, cache) for c in population])
        order = np.argsort(scores)[::-1]
        next_population = [population[order[0]].copy(), population[order[1]].copy()]
        while len(next_population) < POPULATION_SIZE:
            parent_a = tournament_select(population, scores, rng)
            parent_b = tournament_select(population, scores, rng)
            child_a, child_b = crossover(parent_a, parent_b, rng)
            next_population.append(mutate(child_a, rng))
            next_population.append(mutate(child_b, rng))
        population = np.array(next_population[:POPULATION_SIZE])
    scores = np.array([fitness(c, x_train, y_train, cache) for c in population])
    return population[np.argmax(scores)], scores.max()


def test_r2(mask, x_train, y_train, x_test, y_test):
    selected = np.flatnonzero(mask)
    model = make_model().fit(x_train[:, selected], y_train)
    return r2_score(y_test, model.predict(x_test[:, selected]))


features, scores = build_student_dataset()
x_train, x_test, y_train, y_test = train_test_split(
    features, scores, test_size=0.2, random_state=42
)
best_mask, best_fitness = genetic_algorithm(x_train, y_train)
all_mask = np.ones(len(FEATURE_NAMES), dtype=int)

selected = [FEATURE_NAMES[i] for i in np.flatnonzero(best_mask)]
dropped = [FEATURE_NAMES[i] for i in np.flatnonzero(best_mask == 0)]
all_r2 = test_r2(all_mask, x_train, y_train, x_test, y_test)
selected_r2 = test_r2(best_mask, x_train, y_train, x_test, y_test)

print("GENETIC ALGORITHM - FEATURE SELECTION")
print("-" * 45)
print("Best chromosome :", "".join(map(str, best_mask)))
print(f"Best fitness    : {best_fitness:.4f}")
print(f"\nSelected features ({len(selected)}):")
for name in selected:
    print("  -", name)
print(f"\nDropped features ({len(dropped)}):")
for name in dropped:
    print("  -", name)
print(f"\nTest R^2 using all 11 features : {all_r2:.4f}")
print(f"Test R^2 using {len(selected)} features      : {selected_r2:.4f}")
