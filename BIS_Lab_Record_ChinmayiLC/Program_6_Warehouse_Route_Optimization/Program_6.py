from collections import deque
import numpy as np

WAREHOUSE_MAP = [
    "......................",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "......................",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "..##..##..##..##..##..",
    "......................",
]
CELL_SIZE_M = 2.0
DEPOT = (10, 0)
PICK_POINTS = [
    (2, 1),
    (8, 1),
    (3, 4),
    (7, 5),
    (1, 8),
    (9, 8),
    (4, 9),
    (2, 12),
    (8, 13),
    (3, 16),
    (7, 17),
    (9, 20),
    (1, 21),
    (6, 12),
]
LABELS = "ABCDEFGHIJKLMN"
GRID_SIZE = 6
NUM_ITERATIONS = 200
TRANSFER_RATE = 0.9
RELAXATION_RATE = 0.8


def bfs_distances(start):
    rows, cols = len(WAREHOUSE_MAP), len(WAREHOUSE_MAP[0])
    steps = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (row + dr, col + dc)
            if (
                0 <= nxt[0] < rows
                and 0 <= nxt[1] < cols
                and nxt not in steps
                and WAREHOUSE_MAP[nxt[0]][nxt[1]] == "."
            ):
                steps[nxt] = steps[(row, col)] + 1
                queue.append(nxt)
    return steps


NODES = [DEPOT] + PICK_POINTS
DISTANCE = np.array([[CELL_SIZE_M * bfs_distances(a)[b] for b in NODES] for a in NODES])


def route_distance(route):
    stops = [0] + list(route) + [0]
    return sum(DISTANCE[stops[k], stops[k + 1]] for k in range(len(stops) - 1))


def neighbours(row, col):
    return [
        ((row - 1) % GRID_SIZE, col),
        ((row + 1) % GRID_SIZE, col),
        (row, (col - 1) % GRID_SIZE),
        (row, (col + 1) % GRID_SIZE),
    ]


def segment_transfer(own, other, rng):
    start, end = sorted(rng.choice(len(own) + 1, 2, replace=False))
    segment = list(other[start:end])
    rest = [stop for stop in own if stop not in segment]
    return np.array(rest[:start] + segment + rest[start:])


def relax(route, rng):
    i, j = sorted(rng.choice(len(route), 2, replace=False))
    if rng.random() < 0.5:
        new_route = route.copy()
        new_route[i : j + 1] = new_route[i : j + 1][::-1]
        return new_route
    return np.insert(np.delete(route, i), j, route[i])


def update_cell(grid, fitness, row, col, rng):
    best_row, best_col = min(neighbours(row, col), key=lambda cell: fitness[cell])
    candidate = grid[row][col].copy()
    if fitness[best_row, best_col] < fitness[row, col] and rng.random() < TRANSFER_RATE:
        candidate = segment_transfer(candidate, grid[best_row][best_col], rng)
    if rng.random() < RELAXATION_RATE:
        candidate = relax(candidate, rng)
    candidate_fitness = route_distance(candidate)
    if candidate_fitness <= fitness[row, col]:
        return candidate, candidate_fitness
    return grid[row][col], fitness[row, col]


def parallel_cellular_algorithm():
    rng = np.random.default_rng(8)
    grid = [
        [rng.permutation(np.arange(1, len(NODES))) for _ in range(GRID_SIZE)]
        for _ in range(GRID_SIZE)
    ]
    fitness = np.array([[route_distance(route) for route in row] for row in grid])
    initial_route = grid[0][0].copy()
    for _ in range(NUM_ITERATIONS):
        updated = [
            [update_cell(grid, fitness, r, c, rng) for c in range(GRID_SIZE)]
            for r in range(GRID_SIZE)
        ]
        grid = [[cell[0] for cell in row] for row in updated]
        fitness = np.array([[cell[1] for cell in row] for row in updated])
    best_row, best_col = np.unravel_index(np.argmin(fitness), fitness.shape)
    return initial_route, grid[best_row][best_col]


def describe(route):
    return "S -> " + " -> ".join(LABELS[stop - 1] for stop in route) + " -> S"


initial_route, best_route = parallel_cellular_algorithm()

print("PARALLEL CELLULAR ALGORITHM - WAREHOUSE ROUTE")
print("-" * 45)
print("Layout (# shelf, S start, A-N pick points):")
marks = {node: "S" if k == 0 else LABELS[k - 1] for k, node in enumerate(NODES)}
for r, line in enumerate(WAREHOUSE_MAP):
    print("  " + "".join(marks.get((r, c), ch) for c, ch in enumerate(line)))
print(f"\nInitial route   : {route_distance(initial_route):.1f} m")
print(f"Optimised route : {route_distance(best_route):.1f} m")
print(describe(best_route))
