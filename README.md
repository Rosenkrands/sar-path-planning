# Search and Rescue Path Planning

Someone is missing, and a few drones with limited range have to search the most likely places first. Which routes should they fly?
This project compares three ways of planning the routes, in Python.

It was made as an 8th semester project in Mathematics-Economics at Aalborg University in 2021.

Where to search | Routes for two drones
:--------------:|:--------------------:
![Heat map of the search area](demonstration/map_plot.png) | ![Two routes through the search area](demonstration/grasp_solution.png)

Bright squares are the most likely places. The red dots are the people to find, which the drones don't know about beforehand.

## Results

Each method solved 9 maps 30 times. The score is how much of the likely area the drones cover.

Method | Score compared with greedy | Average time
:------|---------------------------:|------------:
Greedy: always fly to the best nearby square | | 2 seconds
Hill climbing: improve the greedy route step by step | +10% | 80 seconds
GRASP: improve many randomised greedy routes and keep the best | +16% | 4.6 minutes

GRASP scored best on all 9 maps. Its advantage over greedy ranged from 4% to 41%.
The numbers are in `benchmark_results.csv`.

## Try it

```
pip install -r requirements.txt
python demonstration.py
```

The demonstration makes a random map and solves it with all three methods, in less than a minute. This is the main part of it:

```python
generated = MapGenerator(map_dim=(20, 20), centers=4)
map_inst = Map(generated.save())

greedy = Greedy(map_inst, min_score=1, nghbr_lvl=1)
greedy.solve(L=75, num_vehicles=2, use_centroids=True, rcl=.9)

hillclimb = HillClimbing(map_inst, greedy, min_score=1, nghbr_lvl=1)
hillclimb.solve(L=75)

grasp = GRASP(map_inst, n_iter=10, rcl=.9, nghbr_lvl=1, num_vehicles=2, L=75, use_centroids=True)
```

`L` is the range of each drone, and `nghbr_lvl` is how far it can fly in one step.

Greedy | Hill climbing | GRASP
:-----:|:-------------:|:----:
![Greedy routes](demonstration/greedy_solution.png) | ![Hill climbing routes](demonstration/hillclimbing_solution.png) | ![GRASP routes](demonstration/grasp_solution.png)

## Repository

- `sar_moe8/map.py`: makes and loads maps, and turns them into a network the drones can fly in
- `sar_moe8/solution.py`: the solution methods. `Cplex` finds the exact best routes, and needs `docplex` and IBM ILOG CPLEX
- `maps/`: the 9 maps used in the results
- `benchmark.py`, `run_grasp.py`: the scripts behind the results
- `results/`: tuning of the GRASP settings
  - `factorial-design-best-after-5.csv`: best score after 5 minutes, for each map and setting
  - `parameter_tuning.csv`: a row for each time the score improved, for each problem and setting

Related projects: [dz](https://github.com/Rosenkrands/dz) divides an area into zones and updates the routes in flight, and [zav](https://github.com/Rosenkrands/zav) uses zones to keep drones apart.

## License

[MIT](LICENSE)
