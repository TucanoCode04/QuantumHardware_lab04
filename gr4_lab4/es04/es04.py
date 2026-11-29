import os

import pandas as pd
from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# Read input
df = pd.read_csv(os.path.join(HERE, "guests.csv"), header=0, index_col=0)

guests = list(df.index)
n_guests = len(guests)
E = df.to_numpy()

T = 4
seats = n_guests // T

print(f"guests: {n_guests}, tables: {T}, seats per table: {seats}")

# QUBO model
x = [[boolean_var(f"x_{i}_{t}") for t in range(T)] for i in range(n_guests)]

f = 0
for t in range(T):
    for i in range(n_guests):
        for j in range(i + 1, n_guests):
            f += E[i][j] * x[i][t] * x[j][t]

P1 = 0
for i in range(n_guests):
    P1 += (sum(x[i][t] for t in range(T)) - 1) ** 2

P2 = 0
for t in range(T):
    P2 += (sum(x[i][t] for i in range(n_guests)) - seats) ** 2

# M = 6 chosen empirically (better affinity than larger M), below the safe bound of 8, so invalid solutions are filtered out
M1 = 6
M2 = 6
model = -f + M1 * P1 + M2 * P2

# Solve
results = anneal_qubo(model, num_anneals=200, anneal_duration=5000)


def is_valid(state):
    one_table_each = all(
        sum(state[f"x_{i}_{t}"] for t in range(T)) == 1 for i in range(n_guests)
    )
    full_tables = all(
        sum(state[f"x_{i}_{t}"] for i in range(n_guests)) == seats for t in range(T)
    )
    return one_table_each and full_tables


valid = [r for r in results if is_valid(r.state)]
print(f"\nValid solutions: {len(valid)} / {len(results)}")
if not valid:
    raise SystemExit("No valid solution found: increase M1/M2 or num_anneals.")

best = min(valid, key=lambda r: r.value)
state = best.state
print("Best valid energy:", best.value)

# Show and check the solution
total_affinity = 0
for t in range(T):
    selected = [i for i in range(n_guests) if state[f"x_{i}_{t}"] == 1]
    affinity = sum(E[i][j] for a, i in enumerate(selected) for j in selected[a + 1:])
    total_affinity += affinity
    names = ", ".join(guests[i] for i in selected)
    print(f"Table {t + 1} ({len(selected)}/{seats}) affinity {affinity:4.0f}: {names}")

print(f"\nTotal affinity: {total_affinity:.0f}")
print(f"Each guest at exactly one table: "
      f"{all(sum(state[f'x_{i}_{t}'] for t in range(T)) == 1 for i in range(n_guests))}")
print(f"Each table has {seats} guests: "
      f"{all(sum(state[f'x_{i}_{t}'] for i in range(n_guests)) == seats for t in range(T))}")
