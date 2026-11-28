"""Tests for the deterministic nearest-neighbor + 2-opt route optimizer."""

import math
import time

from route_optimizer import (
    CHICAGO_COMMUNITY_AREA_CENTROIDS,
    DEPOT_ZONE,
    N_DEMO_STOPS,
    apply_risk_penalty,
    choose_delivery_stops,
    distance_matrix,
    haversine_miles,
    nearest_neighbor_tour,
    optimize_route,
    plan_demo_route,
    tour_length,
    two_opt,
)


def _unit_square_distances():
    # ## Four corners of a unit square, in this order: (0,0), (0,1), (1,0), (1,1).
    coords = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    n = 4
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            dist[i][j] = math.hypot(dx, dy)
    return dist


def _is_valid_tour(tour, n, start=0):
    # ## A valid tour starts and ends at the depot and visits every other stop exactly once.
    if len(tour) != n + 1:
        return False
    if tour[0] != start or tour[-1] != start:
        return False
    inner = tour[1:-1]
    return len(inner) == n - 1 and set(inner) == set(range(n)) - {start}


def test_same_inputs_give_the_same_route():
    # ## Running the optimizer twice on one fixed Chicago set must return the same tour.
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in (32, 8, 6, 24, 41, 76)]
    risks = [0.1, 0.4, 0.2, 0.8, 0.3, 0.5]
    first = optimize_route(coords, start=0, risks=risks, risk_penalty=0.5)
    second = optimize_route(coords, start=0, risks=risks, risk_penalty=0.5)
    assert first["tour"] == second["tour"]
    assert first["distance_miles"] == second["distance_miles"]
    assert first["nn_tour"] == second["nn_tour"]


def test_plan_demo_route_is_deterministic():
    # ## The full demo planner, including stop selection, must also be repeatable.
    risks = {z: 0.2 + (z % 7) * 0.05 for z in range(1, 78)}
    first = plan_demo_route(risks, risk_threshold=0.45)
    second = plan_demo_route(risks, risk_threshold=0.45)
    assert first["tour"] == second["tour"]
    assert first["selected_zones"] == second["selected_zones"]
    assert first["distance_miles"] == second["distance_miles"]


def test_tour_visits_every_stop_once_and_returns_to_depot():
    # ## The optimized demo tour starts at The Loop, visits each chosen stop once, and comes back.
    risks = {z: 0.15 for z in range(1, 78)}
    result = plan_demo_route(risks, risk_threshold=1.0)
    n = 1 + N_DEMO_STOPS
    assert _is_valid_tour(result["tour"], n, start=0)
    assert result["zones"][0] == DEPOT_ZONE
    assert result["stop_rows"][0]["zone"] == DEPOT_ZONE
    assert result["stop_rows"][-1]["zone"] == DEPOT_ZONE
    visited = [result["zones"][i] for i in result["tour"][1:-1]]
    assert visited == list(dict.fromkeys(visited))
    assert set(visited) == set(result["selected_zones"])
    assert len(visited) == N_DEMO_STOPS


def test_optimize_route_returns_valid_tour_on_fixed_set():
    # ## A direct call with six fixed coordinates must also return a closed, no-repeat tour.
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in (32, 8, 6, 24, 41, 76)]
    result = optimize_route(coords, start=0)
    assert _is_valid_tour(result["tour"], len(coords), start=0)


def test_two_opt_is_no_worse_than_nearest_neighbor():
    # ## On a fixed Chicago stop set, the 2-opt tour must not be longer than nearest-neighbor alone.
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in (32, 8, 6, 24, 41, 76, 28, 43)]
    result = optimize_route(coords, start=0)
    assert result["distance_miles"] <= result["nn_distance_miles"] + 1e-12
    assert result["cost_length"] <= result["nn_cost_length"] + 1e-12


def test_two_opt_uncrosses_a_known_worse_tour():
    # ## On a unit square, 2-opt must shorten the crossing path and still beat or match nearest-neighbor.
    dist = _unit_square_distances()
    crossing = [0, 1, 2, 3, 0]
    crossing_len = tour_length(crossing, dist)
    improved = two_opt(crossing, dist)
    improved_len = tour_length(improved, dist)
    assert _is_valid_tour(improved, 4, start=0)
    assert improved_len < crossing_len
    assert improved_len <= 4.0 + 1e-9
    nn = nearest_neighbor_tour(dist, start=0)
    two_opt_from_nn = two_opt(nn, dist)
    assert tour_length(two_opt_from_nn, dist) <= tour_length(nn, dist) + 1e-12


def test_high_risk_preferred_stop_is_swapped_out():
    # ## When Hyde Park is over the threshold, the planner must skip it and use a later alternate.
    risks = {z: 0.1 for z in range(1, 78)}
    risks[41] = 0.9
    selected, skipped = choose_delivery_stops(risks, threshold=0.5)
    assert 41 in skipped
    assert 41 not in selected
    assert 28 in selected
    assert len(selected) == N_DEMO_STOPS


def test_demo_route_finishes_quickly():
    # ## Planning the demo tour, and a larger 77-zone run, must stay well under one second.
    risks = {z: 0.2 for z in range(1, 78)}
    started = time.perf_counter()
    plan_demo_route(risks, risk_threshold=0.5)
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in range(1, 78)]
    optimize_route(coords, start=31)  # area 32 is index 31 when keys are 1..77
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0


def test_haversine_known_distance():
    # ## A short Chicago hop should land in a believable mile range, and a point to itself is zero.
    loop = CHICAGO_COMMUNITY_AREA_CENTROIDS[32]
    near_north = CHICAGO_COMMUNITY_AREA_CENTROIDS[8]
    assert haversine_miles(*loop, *loop) == 0.0
    miles = haversine_miles(*loop, *near_north)
    assert 1.0 < miles < 3.0


def test_risk_penalty_does_not_change_the_mile_matrix():
    # ## Geographic miles stay the same even when the optimizer is guided by risk-weighted costs.
    coords = [CHICAGO_COMMUNITY_AREA_CENTROIDS[z] for z in (32, 8, 6, 24)]
    miles = distance_matrix(coords)
    costs = apply_risk_penalty(miles, [0.0, 0.0, 5.0, 0.0], risk_penalty=1.0)
    assert miles[0][2] * (1.0 + 5.0) == costs[0][2]
    assert miles[0][1] == costs[0][1]


def test_selection_risks_can_diverge_from_tour_costs():
    # ## A high crime score on Lake View should swap it out even if its combined tour risk is low.
    zone_risks = {z: 0.1 for z in range(1, 78)}
    selection = {z: 0.1 for z in range(1, 78)}
    selection[6] = 0.9
    result = plan_demo_route(zone_risks, risk_threshold=0.5, selection_risks=selection)
    assert 6 in result["skipped_zones"]
    assert 6 not in result["selected_zones"]
