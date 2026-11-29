import os

import numpy as np
from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# Read input
with open(os.path.join(HERE, "objects.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_obj, W_max = map(int, lines[0].split())
p = []
w = []
for line in lines[1:]:
    p_i, w_i = map(int, line.split())
    p.append(p_i)
    w.append(w_i)

print(f"n_obj: {n_obj}, W_max: {W_max}")
print(f"preferences: {p}")
print(f"weights:     {w}")

# QUBO model
x = [boolean_var(f"x_{i}") for i in range(n_obj)]

m = int(np.ceil(np.log2(W_max + 1)))
s = [boolean_var(f"s_{k}") for k in range(m)]

total_weight = sum(w[i] * x[i] for i in range(n_obj))
slack = sum(2 ** k * s[k] for k in range(m))
P = (total_weight + slack - W_max) ** 2

f = -sum(p[i] * x[i] for i in range(n_obj))

M = sum(p) + 1
model = f + M * P

print(f"slack bits: {m}, M = {M}")

# Solve
results = anneal_qubo(model, num_anneals=500)
state = results.best.state

print("\nBest energy:", results.best.value)

# Check the solution
taken = [i for i in range(n_obj) if state[f"x_{i}"] == 1]
weight = sum(w[i] for i in taken)
preference = sum(p[i] for i in taken)
S_value = sum(2 ** k * state[f"s_{k}"] for k in range(m))

print(f"Objects taken: {taken}")
print(f"Total weight:     {weight} / {W_max}")
print(f"Total preference: {preference}")
print(f"Slack S = {S_value}  (weight + S = {weight + S_value})")
print(f"Weight constraint respected: {weight <= W_max}")
