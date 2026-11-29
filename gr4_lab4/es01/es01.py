import os

from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# Read input
with open(os.path.join(HERE, "max_cut.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_nodes = int(lines[0])
edges = []
for line in lines[1:]:
    node1, node2, weight = map(int, line.split())
    edges.append((node1, node2, weight))

print(f"n_nodes: {n_nodes}")
print(f"edges (node1, node2, weight): {edges}")

# QUBO model
x = [boolean_var(f"x{i}") for i in range(n_nodes)]

model = 0
for i, j, w in edges:
    model += w * (2 * x[i] * x[j] - x[i] - x[j])

# Solve
results = anneal_qubo(model, num_anneals=100)
state = results.best.state

print("\nBest energy:", results.best.value)

# Check the solution
S1 = [i for i in range(n_nodes) if state[f"x{i}"] == 0]
S2 = [i for i in range(n_nodes) if state[f"x{i}"] == 1]
cut_edges = [(i, j, w) for i, j, w in edges if state[f"x{i}"] != state[f"x{j}"]]
cut_value = sum(w for _, _, w in cut_edges)

print(f"S1 (x=0): {S1}")
print(f"S2 (x=1): {S2}")
print(f"Cut edges: {cut_edges}")
print(f"Cut value: {cut_value}  (total edge weight: {sum(w for _, _, w in edges)})")
print("Cut value == -energy:", cut_value == -results.best.value)
