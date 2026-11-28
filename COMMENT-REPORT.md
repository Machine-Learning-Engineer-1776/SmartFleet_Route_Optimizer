# Comment report — SmartFleet real route optimizer

These are the plain-English `##` comments from the new and changed blocks, in file order, then in the order they appear in each file. Pulling them out should read as a short report of what the new code does. The comments do not change behavior.

## route_optimizer.py

## This module turns a list of stops into one repeatable delivery tour.
## It never uses random numbers, so the same inputs always give the same route.
## Earth radius in miles, used to convert lat/lon pairs into ground distance.
## Assumed city speed in miles per hour, used only to turn distance into an estimated time.
## Assumed operating cost per mile, used only to turn miles saved into a dollar figure.
## This is a scenario rate, not a measured fleet result.
## The Loop (community area 32) is the depot for the demo tour.
## How many delivery stops the Streamlit demo visits before returning to the depot.
## Official Chicago community area names, keyed by the city's 1-77 area numbers.
## Fixed sample coordinates for all 77 Chicago community areas, as (latitude, longitude).
## Areas 1-46 and 48-77 are the mean crime-sample locations in Data/Chicago Crime Sampled.csv.
## Area 47 (Burnside) had no points in that sample, so it uses a published stand-in centroid.
## Planned demo deliveries, in naive visit order. Later entries are safer alternates.
## Convert two lat/lon points into a great-circle distance in miles.
## Build an n-by-n matrix of haversine miles between every pair of stops.
## Raise the cost of entering a stop by its risk score, without changing the true mile matrix.
## Add up the matrix distances along a tour, including every hop in order.
## Build a tour that always walks to the closest unused stop, then returns home.
## Ties go to the lower stop index so the path is fully deterministic.
## Pick the nearest remaining stop, breaking ties by the smaller index.
## Uncross any pair of edges that would shorten the tour, until no such swap remains.
## The depot stays first and last; a swap is kept only when it strictly shortens the tour.
## Reverse the stop window from i through k and keep it if the tour gets shorter.
## Add up true haversine miles along a tour, ignoring any risk penalty used to pick the order.
## Run nearest-neighbor, then 2-opt, on haversine distances (optionally raised by stop risk).
## Take the planned sample stops, swapping any over the risk threshold for the next safer alternate.
## If too many are over the limit, fill with the lowest-risk remaining zones so the tour stays complete.
## Fill any shortfall with the safest unused zones, breaking ties by zone number.
## Turn tour miles into minutes at the assumed city speed, slowing down a little when it is raining.
## Build the demo tour: pick stops, walk them in list order as a baseline, then improve with NN + 2-opt.
## Stop selection can use a narrower score (for example crime only) so the threshold slider stays meaningful.
## Coordinates and risk values follow depot-then-stops order so tour index 0 is always the depot.
## The naive tour visits the chosen stops in the order they were picked, then returns to the depot.
## Walk the optimized tour and record each stop's map position, name, and risk for the UI.

## application.py

## Load the deterministic nearest-neighbor + 2-opt planner used by the route view.
## The gyro file is documented as not being in the repo, so start without it rather than crashing.
## Tell the viewer that the stop pins are a fixed sample set, not a live GPS feed.
## Score each community area with the app's existing risk terms, then plan a deterministic tour.
## Apply the slider sensor weights to the trip-level ADAS and gyro columns.
## Rebuild the humidity-vs-accuracy curve so the sensor panel and alerts stay in sync.
## Turn each zone's share of its own violent-crime count at this hour into a 0-1 crime term.
## Weather risk follows the same thresholds as preprocessing, using the current sliders.
## Combine crime, weather, sensors, sentiment, and traffic into one risk score per zone.
## Compare the crime-risk slider to each zone's crime score, then optimize the remaining stops.
## Weather and sensor terms still guide visit order through the risk-weighted tour cost.
## Compute the tour and the metrics the rest of the page will display.
## Expose the planned-tour figures under the old variable names used later on this page.
## Plot the closed tour in longitude/latitude so the picture matches the map below.
## Label each stop so a reviewer can see the depot and the visit order.
## Use OpenStreetMap tiles so the map still renders without a CartoDB API key.
## Draw the computed tour, coloring each pin by that community area's risk score.
## Report miles and minutes from the computed tour, and only show dollars as an assumed rate.
## Show miles the optimizer cut from the naive visit order, not a random dollar figure.
## This count is how many planned sample stops were swapped for being over the risk threshold.
## Use only non-negative counts from the computed tour so the pie cannot crash.

## tests/test_route_optimizer.py

## Four corners of a unit square, in this order: (0,0), (0,1), (1,0), (1,1).
## A valid tour starts and ends at the depot and visits every other stop exactly once.
## Running the optimizer twice on one fixed Chicago set must return the same tour.
## The full demo planner, including stop selection, must also be repeatable.
## The optimized demo tour starts at The Loop, visits each chosen stop once, and comes back.
## A direct call with six fixed coordinates must also return a closed, no-repeat tour.
## On a fixed Chicago stop set, the 2-opt tour must not be longer than nearest-neighbor alone.
## On a unit square, 2-opt must shorten the crossing path and still beat or match nearest-neighbor.
## When Hyde Park is over the threshold, the planner must skip it and use a later alternate.
## Planning the demo tour, and a larger 77-zone run, must stay well under one second.
## A short Chicago hop should land in a believable mile range, and a point to itself is zero.
## Geographic miles stay the same even when the optimizer is guided by risk-weighted costs.
## A high crime score on Lake View should swap it out even if its combined tour risk is low.

## Dockerfile

## Copy the Streamlit app, the route optimizer, and the sample data folder.
