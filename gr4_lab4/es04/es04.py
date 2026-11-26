"""
Lab 4 - Exercise 4: Guest seating as a QUBO.

20 guests, 4 tables with 5 seats each. Affinity E_ij in {-1, 0, 1, 2}, E_ij = E_ji.

1) Binary variables:
    x_{i,t} = 1 if guest i sits at table t   ->  20 * 4 = 80 variables.

2) Function to optimize (maximize the affinity of guests sitting at the same table):
    f(x) = sum_t sum_{i<j} E_ij * x_{i,t} * x_{j,t}
   x_{i,t}*x_{j,t} = 1 only if i and j are both at table t. Minimize -f(x).

3) Constraints:
    a) each guest at exactly one table:   sum_t x_{i,t} = 1
         P1 = sum_i ( sum_t x_{i,t} - 1 )^2
    b) each table has exactly `seats` guests:   sum_i x_{i,t} = seats
         P2 = sum_t ( sum_i x_{i,t} - seats )^2
   The real constraint is "at most `seats`", but seats * tables == guests,
   so with every guest seated each table must be full: the inequality is an
   equality and no slack variables are needed.

QUBO:
    F(x) = -f(x) + M1*P1 + M2*P2

Penalty coefficients: a guest placed at a second table gains at most
(seats-1) * max(E) = 4 * 2 = 8, which bounds what breaking a constraint can earn.
However, very large penalties make the energy landscape rugged and the annealer
returns valid but poorly optimized seatings. An empirical sweep (100 anneals per value)
gave:
    M = 2      -> no valid solutions
    M = 4..6   -> ~90-96% valid, best affinity 44
    M = 10     -> 100% valid,    best affinity 38
    M = 10^4   -> ~98% valid,    best affinity 29
We use M = 6 and keep the lowest-energy solution among the valid ones.
"""

import os

import pandas as pd
from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- read input ----------
df = pd.read_csv(os.path.join(HERE, "guests.csv"), header=0, index_col=0)

guests = list(df.index)
n_guests = len(guests)
E = df.to_numpy()        # upper-triangular: use E[i][j] with j > i

T = 4                    # number of tables
seats = n_guests // T    # 5 seats per table

print(f"guests: {n_guests}, tables: {T}, seats per table: {seats}")

# ---------- QUBO model ----------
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

M1 = 6
M2 = 6
model = -f + M1 * P1 + M2 * P2

# ---------- solve ----------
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

# ---------- show and check the solution ----------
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
