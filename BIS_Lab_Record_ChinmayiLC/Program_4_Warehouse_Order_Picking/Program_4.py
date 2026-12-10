import math
import numpy as np

AISLE_SPACING = 4.0
BAY_DEPTH = 2.0
WAREHOUSE_DEPTH = 20.0
DEPOT = (0.0, 0.0)
ORDER_ITEMS = [
    ("Rice 5 kg", (1, 7), (4, 2)),
    ("Sugar 1 kg", (2, 3), (5, 9)),
    ("Sunflower Oil", (3, 8), (6, 4)),
    ("Tea Powder", (1, 2), (3, 5)),
    ("Biscuits", (2, 9), (6, 8)),
    ("Detergent", (4, 6), (5, 3)),
    ("Toothpaste", (5, 5), (2, 6)),
    ("Soap Bar", (6, 10), (3, 2)),
    ("Wheat Atta", (1, 9), (4, 8)),
    ("Salt 1 kg", (2, 1), (5, 7)),
    ("Toor Dal", (3, 10), (6, 1)),
    ("Shampoo", (4, 4), (1, 5)),
]
NUM_NESTS = 40
NUM_ITERATIONS = 300
DISCOVERY_PROBABILITY = 0.25
LEVY_BETA = 1.5
MAX_MOVES = 6
BEST_GUIDANCE = 0.3


def slot_point(aisle, bay):
    return (aisle * AISLE_SPACING - AISLE_SPACING / 2, bay * BAY_DEPTH - BAY_DEPTH / 2)


def walk_distance(a, b):
    if math.isclose(a[0], b[0]):
        return abs(a[1] - b[1])
    via_front = a[1] + b[1]
    via_back = 2 * WAREHOUSE_DEPTH - a[1] - b[1]
    return abs(a[0] - b[0]) + min(via_front, via_back)


def nest_slots(nest):
    sequence, choices = nest
    return [ORDER_ITEMS[item][1 + choices[item]] for item in sequence]


def nest_fitness(nest):
    stops = [DEPOT] + [slot_point(*slot) for slot in nest_slots(nest)] + [DEPOT]
    return sum(walk_distance(stops[i], stops[i + 1]) for i in range(len(stops) - 1))


def random_nest(rng):
    return rng.permutation(len(ORDER_ITEMS)), rng.integers(0, 2, len(ORDER_ITEMS))


def levy_step(rng):
    numerator = math.gamma(1 + LEVY_BETA) * math.sin(math.pi * LEVY_BETA / 2)
    denominator = (
        math.gamma((1 + LEVY_BETA) / 2) * LEVY_BETA * 2 ** ((LEVY_BETA - 1) / 2)
    )
    sigma = (numerator / denominator) ** (1 / LEVY_BETA)
    return abs(rng.normal(0, sigma)) / abs(rng.normal(0, 1)) ** (1 / LEVY_BETA)


def best_insertion(sequence, choices, item):
    rest = sequence[sequence != item]
    options = [np.insert(rest, k, item) for k in range(len(rest) + 1)]
    return min(options, key=lambda order: nest_fitness((order, choices)))


def levy_flight(nest, rng):
    sequence, choices = nest[0].copy(), nest[1].copy()
    moves = int(min(MAX_MOVES, 1 + levy_step(rng)))
    for _ in range(moves):
        move = rng.random()
        if move < 0.4:
            i, j = sorted(rng.choice(len(sequence), 2, replace=False))
            sequence[i : j + 1] = sequence[i : j + 1][::-1]
        elif move < 0.7:
            i, j = rng.choice(len(sequence), 2, replace=False)
            sequence = np.insert(np.delete(sequence, i), j, sequence[i])
        else:
            item = int(rng.integers(len(choices)))
            choices[item] = 1 - choices[item]
            sequence = best_insertion(sequence, choices, item)
    return sequence, choices


def cuckoo_search():
    rng = np.random.default_rng(5)
    nests = [random_nest(rng) for _ in range(NUM_NESTS)]
    fitness = np.array([nest_fitness(n) for n in nests])
    best_nest = nests[int(np.argmin(fitness))]
    best_fitness = fitness.min()
    for _ in range(NUM_ITERATIONS):
        for i in range(NUM_NESTS):
            start = best_nest if rng.random() < BEST_GUIDANCE else nests[i]
            cuckoo = levy_flight(start, rng)
            cuckoo_fitness = nest_fitness(cuckoo)
            if cuckoo_fitness <= fitness[i]:
                nests[i], fitness[i] = cuckoo, cuckoo_fitness
        if fitness.min() < best_fitness:
            best_nest, best_fitness = nests[int(np.argmin(fitness))], fitness.min()
        for i in np.argsort(fitness)[::-1][: int(DISCOVERY_PROBABILITY * NUM_NESTS)]:
            nests[i] = random_nest(rng)
            fitness[i] = nest_fitness(nests[i])
        worst = int(np.argmax(fitness))
        nests[worst], fitness[worst] = best_nest, best_fitness
    return best_nest, best_fitness


best_nest, best_distance = cuckoo_search()
primary_order = (np.arange(len(ORDER_ITEMS)), np.zeros(len(ORDER_ITEMS), dtype=int))

print("CUCKOO SEARCH - WAREHOUSE ORDER PICKING")
print("-" * 45)
print(f"{'Step':<6}{'Item':<16}{'Location':>10}")
for step, (item, slot) in enumerate(zip(best_nest[0], nest_slots(best_nest)), 1):
    print(f"{step:<6}{ORDER_ITEMS[item][0]:<16}{'A%d-B%02d' % slot:>10}")
print(f"\nOrder-list picking distance : {nest_fitness(primary_order):.1f} m")
print(f"Cuckoo Search distance      : {best_distance:.1f} m")
