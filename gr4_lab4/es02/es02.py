"""
Lab 4 - Exercise 2: Graph coloring as a QUBO.

x_{i,c} = 1 if node i is assigned color c.

Constraint 1 - each node has exactly one color (equality):
    P1 = sum_i ( sum_c x_{i,c} - 1 )^2
Constraint 2 - adjacent nodes have different colors:  x_{i,c} + x_{j,c} <= 1
    penalty for this inequality: x_{i,c} * x_{j,c}  (1 only if both are 1, no slack needed)
    P2 = sum_{(i,j) in E} sum_c x_{i,c} * x_{j,c}

There is no objective function, only penalties:
    F(x) = M1*P1 + M2*P2,   energy 0  <=>  valid coloring.
"""

import os

from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- read input ----------
with open(os.path.join(HERE, "graph_coloring.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_nodes, n_colors = map(int, lines[0].split())
edges = []
for line in lines[1:]:
    node1, node2 = map(int, line.split())
    edges.append((node1, node2))

print(f"n_nodes: {n_nodes}, n_colors: {n_colors}")
print(f"edges: {edges}")

# ---------- QUBO model ----------
x = [[boolean_var(f"x_{i}_{c}") for c in range(n_colors)] for i in range(n_nodes)]

P1 = 0
for i in range(n_nodes):
    P1 += (sum(x[i][c] for c in range(n_colors)) - 1) ** 2

P2 = 0
for i, j in edges:
    for c in range(n_colors):
        P2 += x[i][c] * x[j][c]

# No objective to compete with: any positive coefficient works.
M1 = 1
M2 = 1
model = M1 * P1 + M2 * P2

# ---------- solve ----------
results = anneal_qubo(model, num_anneals=100)
state = results.best.state

print("\nBest energy:", results.best.value)

# ---------- check the solution ----------
colors = {}
for i in range(n_nodes):
    assigned = [c for c in range(n_colors) if state[f"x_{i}_{c}"] == 1]
    colors[i] = assigned
    print(f"node {i} -> color {assigned}")

one_color_each = all(len(colors[i]) == 1 for i in range(n_nodes))
no_conflicts = all(
    state[f"x_{i}_{c}"] * state[f"x_{j}_{c}"] == 0
    for i, j in edges for c in range(n_colors)
)

print(f"\nEvery node has exactly one color: {one_color_each}")
print(f"No adjacent nodes share a color: {no_conflicts}")
print(f"Valid coloring: {one_color_each and no_conflicts}")
