"""Deterministic nearest-neighbor + 2-opt tour over fixed sample coordinates.

## This module turns a list of stops into one repeatable delivery tour.
## It never uses random numbers, so the same inputs always give the same route.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ## Earth radius in miles, used to convert lat/lon pairs into ground distance.
EARTH_RADIUS_MILES = 3958.7613

# ## Assumed city speed in miles per hour, used only to turn distance into an estimated time.
ASSUMED_SPEED_MPH = 20.0

# ## Assumed operating cost per mile, used only to turn miles saved into a dollar figure.
# ## This is a scenario rate, not a measured fleet result.
ASSUMED_COST_PER_MILE = 0.70

# ## The Loop (community area 32) is the depot for the demo tour.
DEPOT_ZONE = 32

# ## How many delivery stops the Streamlit demo visits before returning to the depot.
N_DEMO_STOPS = 5

# ## Official Chicago community area names, keyed by the city's 1-77 area numbers.
COMMUNITY_AREA_NAMES: Dict[int, str] = {
    1: "Rogers Park",
    2: "West Ridge",
    3: "Uptown",
    4: "Lincoln Square",
    5: "North Center",
    6: "Lake View",
    7: "Lincoln Park",
    8: "Near North Side",
    9: "Edison Park",
    10: "Norwood Park",
    11: "Jefferson Park",
    12: "Forest Glen",
    13: "North Park",
    14: "Albany Park",
    15: "Portage Park",
    16: "Irving Park",
    17: "Dunning",
    18: "Montclare",
    19: "Belmont Cragin",
    20: "Hermosa",
    21: "Avondale",
    22: "Logan Square",
    23: "Humboldt Park",
    24: "West Town",
    25: "Austin",
    26: "West Garfield Park",
    27: "East Garfield Park",
    28: "Near West Side",
    29: "North Lawndale",
    30: "South Lawndale",
    31: "Lower West Side",
    32: "The Loop",
    33: "Near South Side",
    34: "Armour Square",
    35: "Douglas",
    36: "Oakland",
    37: "Fuller Park",
    38: "Grand Boulevard",
    39: "Kenwood",
    40: "Washington Park",
    41: "Hyde Park",
    42: "Woodlawn",
    43: "South Shore",
    44: "Chatham",
    45: "Avalon Park",
    46: "South Chicago",
    47: "Burnside",
    48: "Calumet Heights",
    49: "Roseland",
    50: "Pullman",
    51: "South Deering",
    52: "East Side",
    53: "West Pullman",
    54: "Riverdale",
    55: "Hegewisch",
    56: "Garfield Ridge",
    57: "Archer Heights",
    58: "Brighton Park",
    59: "McKinley Park",
    60: "Bridgeport",
    61: "New City",
    62: "West Elsdon",
    63: "Gage Park",
    64: "Clearing",
    65: "West Lawn",
    66: "Chicago Lawn",
    67: "West Englewood",
    68: "Englewood",
    69: "Greater Grand Crossing",
    70: "Ashburn",
    71: "Auburn Gresham",
    72: "Beverly",
    73: "Washington Heights",
    74: "Mount Greenwood",
    75: "Morgan Park",
    76: "O'Hare",
    77: "Edgewater",
}

# ## Fixed sample coordinates for all 77 Chicago community areas, as (latitude, longitude).
# ## Areas 1-46 and 48-77 are the mean crime-sample locations in Data/Chicago Crime Sampled.csv.
# ## Area 47 (Burnside) had no points in that sample, so it uses a published stand-in centroid.
CHICAGO_COMMUNITY_AREA_CENTROIDS: Dict[int, Tuple[float, float]] = {
    1: (42.012491, -87.669414),
    2: (41.995889, -87.695141),
    3: (41.965648, -87.656651),
    4: (41.969551, -87.688069),
    5: (41.944418, -87.680309),
    6: (41.943619, -87.654048),
    7: (41.925395, -87.649044),
    8: (41.897374, -87.632199),
    9: (42.001411, -87.813941),
    10: (41.988168, -87.800295),
    11: (41.974726, -87.766256),
    12: (41.988728, -87.746161),
    13: (41.992861, -87.716512),
    14: (41.968627, -87.722217),
    15: (41.951086, -87.761338),
    16: (41.954685, -87.720416),
    17: (41.944255, -87.799157),
    18: (41.932585, -87.801723),
    19: (41.926810, -87.763501),
    20: (41.922207, -87.732330),
    21: (41.938902, -87.715936),
    22: (41.922254, -87.699651),
    23: (41.899260, -87.720534),
    24: (41.900923, -87.671604),
    25: (41.893363, -87.763727),
    26: (41.880628, -87.726502),
    27: (41.876796, -87.706553),
    28: (41.877602, -87.660222),
    29: (41.862428, -87.714861),
    30: (41.845416, -87.711358),
    31: (41.854345, -87.667134),
    32: (41.879288, -87.627347),
    33: (41.859611, -87.624975),
    34: (41.841314, -87.634951),
    35: (41.835705, -87.620848),
    36: (41.825579, -87.608792),
    37: (41.817354, -87.631233),
    38: (41.812001, -87.616834),
    39: (41.809819, -87.599529),
    40: (41.789653, -87.620695),
    41: (41.799083, -87.596680),
    42: (41.777495, -87.600933),
    43: (41.764270, -87.575326),
    44: (41.743994, -87.610733),
    45: (41.744444, -87.585292),
    46: (41.743029, -87.559426),
    47: (41.729680, -87.596450),
    48: (41.732194, -87.576267),
    49: (41.701285, -87.624289),
    50: (41.707844, -87.598145),
    51: (41.715486, -87.565742),
    52: (41.707436, -87.534126),
    53: (41.676631, -87.637810),
    54: (41.659325, -87.615222),
    55: (41.662524, -87.540714),
    56: (41.798428, -87.757199),
    57: (41.814711, -87.725543),
    58: (41.816966, -87.696345),
    59: (41.828649, -87.670676),
    60: (41.836084, -87.650603),
    61: (41.804574, -87.661468),
    62: (41.792460, -87.736008),
    63: (41.795218, -87.699338),
    64: (41.777701, -87.773225),
    65: (41.772559, -87.729527),
    66: (41.776951, -87.695632),
    67: (41.776356, -87.665014),
    68: (41.769912, -87.644086),
    69: (41.761552, -87.616306),
    70: (41.746555, -87.713124),
    71: (41.747205, -87.657943),
    72: (41.718376, -87.672632),
    73: (41.721248, -87.648117),
    74: (41.687185, -87.705958),
    75: (41.686523, -87.659872),
    76: (41.974983, -87.871912),
    77: (41.985248, -87.663468),
}

# ## Planned demo deliveries, in naive visit order. Later entries are safer alternates.
PREFERRED_STOPS: List[int] = [
    8,   # Near North Side
    6,   # Lake View
    24,  # West Town
    41,  # Hyde Park
    76,  # O'Hare
    28,  # Near West Side (alternate)
    43,  # South Shore (alternate)
    25,  # Austin (alternate)
    1,   # Rogers Park (alternate)
    49,  # Roseland (alternate)
]


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # ## Convert two lat/lon points into a great-circle distance in miles.
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(min(1.0, math.sqrt(a)))


def distance_matrix(coords: Sequence[Tuple[float, float]]) -> List[List[float]]:
    # ## Build an n-by-n matrix of haversine miles between every pair of stops.
    n = len(coords)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        lat1, lon1 = coords[i]
        for j in range(i + 1, n):
            lat2, lon2 = coords[j]
            miles = haversine_miles(lat1, lon1, lat2, lon2)
            matrix[i][j] = miles
            matrix[j][i] = miles
    return matrix


def apply_risk_penalty(
    miles: Sequence[Sequence[float]],
    risks: Sequence[float],
    risk_penalty: float,
) -> List[List[float]]:
    # ## Raise the cost of entering a stop by its risk score, without changing the true mile matrix.
    n = len(miles)
    if risk_penalty == 0:
        return [row[:] for row in miles]
    costs = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            costs[i][j] = miles[i][j] * (1.0 + risk_penalty * risks[j])
    return costs


def tour_length(tour: Sequence[int], dist: Sequence[Sequence[float]]) -> float:
    # ## Add up the matrix distances along a tour, including every hop in order.
    total = 0.0
    for a, b in zip(tour[:-1], tour[1:]):
        total += dist[a][b]
    return total


def nearest_neighbor_tour(dist: Sequence[Sequence[float]], start: int = 0) -> List[int]:
    # ## Build a tour that always walks to the closest unused stop, then returns home.
    # ## Ties go to the lower stop index so the path is fully deterministic.
    n = len(dist)
    if n == 0:
        return []
    if n == 1:
        return [start, start]
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    current = start
    while unvisited:
        # ## Pick the nearest remaining stop, breaking ties by the smaller index.
        next_stop = min(unvisited, key=lambda j: (dist[current][j], j))
        tour.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop
    tour.append(start)
    return tour


def two_opt(tour: Sequence[int], dist: Sequence[Sequence[float]]) -> List[int]:
    # ## Uncross any pair of edges that would shorten the tour, until no such swap remains.
    # ## The depot stays first and last; a swap is kept only when it strictly shortens the tour.
    if len(tour) <= 4:
        return list(tour)
    best = list(tour)
    best_len = tour_length(best, dist)
    improved = True
    while improved:
        improved = False
        n = len(best) - 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                # ## Reverse the stop window from i through k and keep it if the tour gets shorter.
                candidate = best[:i] + best[i : k + 1][::-1] + best[k + 1 :]
                candidate_len = tour_length(candidate, dist)
                if candidate_len + 1e-12 < best_len:
                    best = candidate
                    best_len = candidate_len
                    improved = True
                    break
            if improved:
                break
    return best


def geographic_miles(tour: Sequence[int], coords: Sequence[Tuple[float, float]]) -> float:
    # ## Add up true haversine miles along a tour, ignoring any risk penalty used to pick the order.
    total = 0.0
    for a, b in zip(tour[:-1], tour[1:]):
        lat1, lon1 = coords[a]
        lat2, lon2 = coords[b]
        total += haversine_miles(lat1, lon1, lat2, lon2)
    return total


def optimize_route(
    coords: Sequence[Tuple[float, float]],
    start: int = 0,
    risks: Optional[Sequence[float]] = None,
    risk_penalty: float = 0.0,
) -> Dict[str, object]:
    # ## Run nearest-neighbor, then 2-opt, on haversine distances (optionally raised by stop risk).
    if not coords:
        raise ValueError("coords must not be empty")
    if start < 0 or start >= len(coords):
        raise ValueError("start must be a valid stop index")
    miles = distance_matrix(coords)
    if risks is None:
        risk_list = [0.0] * len(coords)
    else:
        if len(risks) != len(coords):
            raise ValueError("risks must have one value per stop")
        risk_list = [float(r) for r in risks]
    costs = apply_risk_penalty(miles, risk_list, risk_penalty)
    nn_tour = nearest_neighbor_tour(costs, start=start)
    opt_tour = two_opt(nn_tour, costs)
    return {
        "tour": opt_tour,
        "nn_tour": nn_tour,
        "cost_length": tour_length(opt_tour, costs),
        "nn_cost_length": tour_length(nn_tour, costs),
        "distance_miles": geographic_miles(opt_tour, coords),
        "nn_distance_miles": geographic_miles(nn_tour, coords),
    }


def choose_delivery_stops(
    risks: Mapping[int, float],
    threshold: float,
    n_stops: int = N_DEMO_STOPS,
    preferred: Optional[Sequence[int]] = None,
    depot: int = DEPOT_ZONE,
    all_zones: Optional[Iterable[int]] = None,
) -> Tuple[List[int], List[int]]:
    # ## Take the planned sample stops, swapping any over the risk threshold for the next safer alternate.
    # ## If too many are over the limit, fill with the lowest-risk remaining zones so the tour stays complete.
    preferred_list = list(preferred) if preferred is not None else list(PREFERRED_STOPS)
    zone_list = list(all_zones) if all_zones is not None else list(range(1, 78))
    selected: List[int] = []
    skipped: List[int] = []
    for zone in preferred_list:
        if zone == depot:
            continue
        if len(selected) >= n_stops:
            break
        if risks.get(zone, 0.0) > threshold:
            skipped.append(zone)
            continue
        selected.append(zone)
    if len(selected) < n_stops:
        # ## Fill any shortfall with the safest unused zones, breaking ties by zone number.
        remaining = [z for z in zone_list if z != depot and z not in selected]
        remaining.sort(key=lambda z: (risks.get(z, 0.0), z))
        for zone in remaining:
            selected.append(zone)
            if len(selected) >= n_stops:
                break
    return selected[:n_stops], skipped


def estimate_travel_time_minutes(distance_miles: float, precip_in: float = 0.0) -> float:
    # ## Turn tour miles into minutes at the assumed city speed, slowing down a little when it is raining.
    speed = ASSUMED_SPEED_MPH / (1.0 + 0.3 * max(0.0, precip_in))
    if speed <= 0:
        return 0.0
    return 60.0 * distance_miles / speed


def plan_demo_route(
    zone_risks: Mapping[int, float],
    risk_threshold: float,
    precip_in: float = 0.0,
    risk_penalty: float = 0.5,
    depot: int = DEPOT_ZONE,
    n_stops: int = N_DEMO_STOPS,
    selection_risks: Optional[Mapping[int, float]] = None,
) -> Dict[str, object]:
    # ## Build the demo tour: pick stops, walk them in list order as a baseline, then improve with NN + 2-opt.
    # ## Stop selection can use a narrower score (for example crime only) so the threshold slider stays meaningful.
    selected, skipped = choose_delivery_stops(
        selection_risks if selection_risks is not None else zone_risks,
        risk_threshold,
        n_stops=n_stops,
        depot=depot,
    )
    if len(selected) < n_stops:
        raise ValueError("not enough zones remain to build a complete demo tour")

    # ## Coordinates and risk values follow depot-then-stops order so tour index 0 is always the depot.
    zones = [depot] + selected
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in zones]
    risks = [float(zone_risks.get(z, 0.0)) for z in zones]

    # ## The naive tour visits the chosen stops in the order they were picked, then returns to the depot.
    naive_tour = list(range(len(zones))) + [0]
    naive_miles = geographic_miles(naive_tour, coords)

    result = optimize_route(coords, start=0, risks=risks, risk_penalty=risk_penalty)
    opt_tour = list(result["tour"])
    opt_miles = float(result["distance_miles"])
    miles_saved = naive_miles - opt_miles

    # ## Walk the optimized tour and record each stop's map position, name, and risk for the UI.
    stop_rows = []
    for idx in opt_tour:
        zone = zones[idx]
        lat, lon = coords[idx]
        stop_rows.append(
            {
                "zone": zone,
                "name": COMMUNITY_AREA_NAMES.get(zone, f"Area {zone}"),
                "lat": lat,
                "lon": lon,
                "risk": risks[idx],
                "is_depot": zone == depot,
            }
        )

    return {
        "depot": depot,
        "selected_zones": selected,
        "skipped_zones": skipped,
        "zones": zones,
        "coords": coords,
        "tour": opt_tour,
        "nn_tour": result["nn_tour"],
        "naive_tour": naive_tour,
        "stop_rows": stop_rows,
        "distance_miles": opt_miles,
        "nn_distance_miles": float(result["nn_distance_miles"]),
        "naive_distance_miles": naive_miles,
        "miles_saved": miles_saved,
        "est_time_minutes": estimate_travel_time_minutes(opt_miles, precip_in=precip_in),
        "naive_time_minutes": estimate_travel_time_minutes(naive_miles, precip_in=precip_in),
        "assumed_savings_dollars": max(0.0, miles_saved) * ASSUMED_COST_PER_MILE,
        "risk_avoided": len(skipped),
    }
