import numpy as np

LATITUDE = 12.97
RATED_POWER_W = 400.0
TEMP_COEFF = -0.0035
NOCT = 45.0
ALBEDO = 0.20
DERATE = 0.86
MID_MONTH_DAY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
CLEARNESS = np.array(
    [0.79, 0.79, 0.76, 0.73, 0.68, 0.53, 0.50, 0.52, 0.56, 0.62, 0.67, 0.75]
)
AMBIENT_TEMP = np.array([26, 29, 31, 32, 31, 27, 26, 26, 27, 27, 26, 25])
HOURS = np.arange(6.0, 18.0001, 0.25)
BOUNDS = np.array([[0.0, 60.0], [90.0, 270.0]])
NUM_WOLVES = 20
NUM_ITERATIONS = 60

latitude = np.radians(LATITUDE)
declination = np.radians(23.45 * np.sin(np.radians(360 * (284 + MID_MONTH_DAY) / 365)))
hour_angle = np.radians(15 * (HOURS - 12))
declination, hour_angle = np.meshgrid(declination, hour_angle, indexing="ij")
SUN_EAST = -np.cos(declination) * np.sin(hour_angle)
SUN_NORTH = np.cos(latitude) * np.sin(declination) - np.sin(latitude) * np.cos(
    declination
) * np.cos(hour_angle)
SUN_UP = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
    declination
) * np.cos(hour_angle)

cos_zenith = np.clip(SUN_UP, 0, 1)
zenith_deg = np.degrees(np.arccos(cos_zenith))
air_mass = 1 / (
    cos_zenith + 0.50572 * np.maximum(96.07995 - zenith_deg, 1e-3) ** -1.6364
)
clear_beam = np.where(cos_zenith > 0.01, 1353 * 0.7 ** (air_mass**0.678), 0)
BEAM = CLEARNESS[:, None] * clear_beam
DIFFUSE = clear_beam * (0.10 + 0.30 * (1 - CLEARNESS[:, None])) * (cos_zenith > 0.01)
GLOBAL = BEAM * cos_zenith + DIFFUSE


def annual_energy_kwh(position):
    tilt, azimuth = np.radians(position[0]), np.radians(position[1])
    cos_incidence = np.clip(
        np.sin(tilt) * np.sin(azimuth) * SUN_EAST
        + np.sin(tilt) * np.cos(azimuth) * SUN_NORTH
        + np.cos(tilt) * SUN_UP,
        0,
        None,
    )
    irradiance = (
        BEAM * cos_incidence
        + DIFFUSE * (1 + np.cos(tilt)) / 2
        + GLOBAL * ALBEDO * (1 - np.cos(tilt)) / 2
    )
    cell_temp = AMBIENT_TEMP[:, None] + (NOCT - 20) / 800 * irradiance
    power = (
        DERATE * RATED_POWER_W * irradiance / 1000 * (1 + TEMP_COEFF * (cell_temp - 25))
    )
    return (power.sum(axis=1) * 0.25 / 1000 * DAYS_IN_MONTH).sum()


def grey_wolf_optimizer():
    rng = np.random.default_rng(21)
    lower, upper = BOUNDS[:, 0], BOUNDS[:, 1]
    wolves = rng.uniform(lower, upper, (NUM_WOLVES, 2))
    leaders = wolves[:3].copy()
    leader_energy = np.full(3, -np.inf)
    for iteration in range(NUM_ITERATIONS):
        energy = np.array([annual_energy_kwh(w) for w in wolves])
        pool = np.vstack([leaders, wolves])
        pool_energy = np.concatenate([leader_energy, energy])
        top = np.argsort(pool_energy)[::-1][:3]
        leaders, leader_energy = pool[top].copy(), pool_energy[top]
        a = 2 - 2 * iteration / NUM_ITERATIONS
        for i in range(NUM_WOLVES):
            moves = []
            for leader in leaders:
                coeff_a = 2 * a * rng.random(2) - a
                coeff_c = 2 * rng.random(2)
                moves.append(leader - coeff_a * np.abs(coeff_c * leader - wolves[i]))
            wolves[i] = np.clip(np.mean(moves, axis=0), lower, upper)
    return leaders[0], leader_energy[0]


best, best_energy = grey_wolf_optimizer()
flat_energy = annual_energy_kwh([0, 180])
east_energy = annual_energy_kwh([25, 90])

print("GREY WOLF OPTIMIZER - SOLAR PANEL ORIENTATION (BENGALURU, 400 W)")
print("-" * 64)
print(f"Optimal tilt angle  : {best[0]:.2f} deg")
print(f"Optimal azimuth     : {best[1]:.2f} deg (180 = South)")
print(f"Annual energy       : {best_energy:.2f} kWh")
print(f"\nFlat panel (0 deg)  : {flat_energy:.2f} kWh")
print(f"East-facing (25 deg): {east_energy:.2f} kWh")
print(f"Gain over flat      : {100 * (best_energy - flat_energy) / flat_energy:.2f} %")
