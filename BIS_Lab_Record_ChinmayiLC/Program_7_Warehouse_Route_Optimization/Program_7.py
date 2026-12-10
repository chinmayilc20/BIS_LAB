import numpy as np

AISLE_SPACING = 3.0
CROSS_AISLES = (0.0, 12.0, 24.0)
DEPOT = (0.0, 0.0)
PICK_LIST = [
    ("R1-05", 1, 5.0),
    ("R1-20", 1, 20.0),
    ("R2-15", 2, 15.0),
    ("R3-03", 3, 3.0),
    ("R3-22", 3, 22.0),
    ("R4-09", 4, 9.0),
    ("R4-17", 4, 17.0),
    ("R5-13", 5, 13.0),
    ("R6-02", 6, 2.0),
    ("R6-21", 6, 21.0),
    ("R7-07", 7, 7.0),
    ("R7-16", 7, 16.0),
    ("R8-10", 8, 10.0),
    ("R8-23", 8, 23.0),
    ("R2-08", 2, 8.0),
]
CODON_COUNT = 64
EXPRESSION_WINDOW = 4
POPULATION_SIZE = 100
NUM_GENERATIONS = 150
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.08


def point(index):
    return (PICK_LIST[index][1] * AISLE_SPACING, PICK_LIST[index][2])


def travel(a, b):
    if a[0] == b[0]:
        return abs(a[1] - b[1])
    return abs(a[0] - b[0]) + min(abs(a[1] - c) + abs(b[1] - c) for c in CROSS_AISLES)


def express(genome):
    remaining = list(range(len(PICK_LIST)))
    position = DEPOT
    route = []
    for codon in genome:
        remaining.sort(key=lambda item: (travel(position, point(item)), item))
        chosen = remaining.pop(codon % min(len(remaining), EXPRESSION_WINDOW))
        route.append(chosen)
        position = point(chosen)
    return route


def route_distance(route):
    stops = [DEPOT] + [point(i) for i in route] + [DEPOT]
    return sum(travel(stops[k], stops[k + 1]) for k in range(len(stops) - 1))


def tournament(population, fitness, rng):
    contenders = rng.choice(len(population), 3, replace=False)
    return population[contenders[np.argmin(fitness[contenders])]].copy()


def crossover(mother, father, rng):
    if rng.random() >= CROSSOVER_RATE:
        return mother.copy(), father.copy()
    i, j = sorted(rng.choice(len(mother) + 1, 2, replace=False))
    daughter, son = mother.copy(), father.copy()
    daughter[i:j], son[i:j] = father[i:j], mother[i:j]
    return daughter, son


def mutate(genome, rng):
    mask = rng.random(len(genome)) < MUTATION_RATE
    genome[mask] = rng.integers(0, CODON_COUNT, mask.sum())
    return genome


def gene_expression_algorithm():
    rng = np.random.default_rng(4)
    population = rng.integers(0, CODON_COUNT, (POPULATION_SIZE, len(PICK_LIST)))
    best_genome, best_fitness = None, float("inf")
    for _ in range(NUM_GENERATIONS):
        fitness = np.array([route_distance(express(g)) for g in population])
        order = np.argsort(fitness)
        if fitness[order[0]] < best_fitness:
            best_genome, best_fitness = population[order[0]].copy(), fitness[order[0]]
        offspring = [population[order[0]].copy(), population[order[1]].copy()]
        while len(offspring) < POPULATION_SIZE:
            mother = tournament(population, fitness, rng)
            father = tournament(population, fitness, rng)
            daughter, son = crossover(mother, father, rng)
            offspring.extend([mutate(daughter, rng), mutate(son, rng)])
        population = np.array(offspring[:POPULATION_SIZE])
    return best_genome, best_fitness


best_genome, best_distance = gene_expression_algorithm()
best_route = express(best_genome)
listed_route = list(range(len(PICK_LIST)))

print("GENE EXPRESSION ALGORITHM - WAREHOUSE PICKING ROUTE")
print("-" * 51)
print("Best genome (codons):")
print(" ", " ".join(str(codon) for codon in best_genome))
print("\nExpressed picking route:")
names = [PICK_LIST[i][0] for i in best_route]
print("  Depot -> " + " -> ".join(names[:7]) + " ->")
print("  " + " -> ".join(names[7:]) + " -> Depot")
print(f"\nPick-list order distance : {route_distance(listed_route):.1f} m")
print(f"GEA route distance       : {best_distance:.1f} m")
