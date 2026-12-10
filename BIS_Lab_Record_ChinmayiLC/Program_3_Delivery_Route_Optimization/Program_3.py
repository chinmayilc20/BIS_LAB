import math
import numpy as np

LOCATIONS = [
    ("Depot (Basavanagudi)", 12.9411, 77.5655),
    ("Jayanagar", 12.9250, 77.5838),
    ("JP Nagar", 12.9077, 77.5851),
    ("Banashankari", 12.9255, 77.5468),
    ("BTM Layout", 12.9166, 77.6101),
    ("Koramangala", 12.9352, 77.6245),
    ("HSR Layout", 12.9116, 77.6474),
    ("Indiranagar", 12.9784, 77.6408),
    ("MG Road", 12.9756, 77.6050),
    ("Malleshwaram", 13.0035, 77.5710),
    ("Rajajinagar", 12.9915, 77.5520),
    ("Vijayanagar", 12.9719, 77.5350),
    ("Majestic", 12.9767, 77.5713),
]
NUM_ANTS = 30
NUM_ITERATIONS = 150
ALPHA = 1.0
BETA = 3.0
EVAPORATION = 0.2
Q = 50.0


def distance_matrix():
    lat0 = LOCATIONS[0][1]
    points = np.array(
        [
            (
                (lon - LOCATIONS[0][2]) * 111.32 * math.cos(math.radians(lat0)),
                (lat - lat0) * 111.32,
            )
            for _, lat, lon in LOCATIONS
        ]
    )
    difference = points[:, None, :] - points[None, :, :]
    return np.sqrt((difference**2).sum(axis=2))


def route_length(route, distances):
    return sum(
        distances[route[i], route[(i + 1) % len(route)]] for i in range(len(route))
    )


def build_route(pheromone, heuristic, rng):
    route = [0]
    unvisited = list(range(1, len(pheromone)))
    while unvisited:
        current = route[-1]
        weights = (
            pheromone[current, unvisited] ** ALPHA
            * heuristic[current, unvisited] ** BETA
        )
        next_city = unvisited[rng.choice(len(unvisited), p=weights / weights.sum())]
        route.append(next_city)
        unvisited.remove(next_city)
    return route


def ant_colony_optimization(distances):
    rng = np.random.default_rng(3)
    n = len(distances)
    pheromone = np.full((n, n), 0.1)
    heuristic = np.zeros((n, n))
    heuristic[distances > 0] = 1.0 / distances[distances > 0]
    best_route, best_length = None, float("inf")
    for _ in range(NUM_ITERATIONS):
        routes = [build_route(pheromone, heuristic, rng) for _ in range(NUM_ANTS)]
        pheromone *= 1 - EVAPORATION
        for route in routes:
            length = route_length(route, distances)
            if length < best_length:
                best_route, best_length = route, length
            for i in range(n):
                a, b = route[i], route[(i + 1) % n]
                pheromone[a, b] += Q / length
                pheromone[b, a] += Q / length
    return best_route, best_length


distances = distance_matrix()
best_route, best_length = ant_colony_optimization(distances)
listed_route = list(range(len(LOCATIONS)))

print("ANT COLONY OPTIMIZATION - DELIVERY ROUTE")
print("-" * 45)
print("Optimised delivery sequence:")
for step, city in enumerate(best_route + [0]):
    print(f"  {step:>2}. {LOCATIONS[city][0]}")
print(f"\nListed-order route length : {route_length(listed_route, distances):.2f} km")
print(f"ACO route length          : {best_length:.2f} km")
