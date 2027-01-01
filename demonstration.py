"""The example from the README. Run it from the root of the repository."""
import matplotlib.pyplot as plt
import numpy as np

from sar_moe8.map import MapGenerator, Map
from sar_moe8.solution import Greedy, HillClimbing, GRASP

np.random.seed(8)

# Generate a map, save it in maps/ and load it again
generated = MapGenerator(map_dim=(20, 20), centers=4)
generated.plot()
map_inst = Map(generated.save())
map_inst.plot_flows(nghbr_lvl=1, show_nodes=True, plot_base=False)

greedy = Greedy(map_inst, min_score=1, nghbr_lvl=1)
greedy.solve(L=75, num_vehicles=2, use_centroids=True, rcl=.9)
greedy.plot(single_ax=True)

hillclimb = HillClimbing(map_inst, greedy, min_score=1, nghbr_lvl=1)
hillclimb.solve(L=75)
hillclimb.plot(single_ax=True)

grasp = GRASP(
    map_inst,
    n_iter=10,
    rcl=.9,
    nghbr_lvl=1,
    num_vehicles=2,
    L=75,
    use_centroids=True
)
grasp.plot(single_ax=True)

print('Score: greedy', greedy.score, '| hill climbing', hillclimb.score_improvement[1],
      '| GRASP', grasp.score_improvement[1])

plt.show()
