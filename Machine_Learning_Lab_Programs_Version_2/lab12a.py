import numpy as np
rng = np.random.default_rng(1)

world = ["S..X", "....", ".X.G"]     # S start, X pit, G goal
R, C = 3, 4
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]    # up down < >

def step(s, a):                      # the environment
    r = min(max(s // C + moves[a][0], 0), R - 1)
    c = min(max(s % C + moves[a][1], 0), C - 1)
    cell = world[r][c]
    reward = {"G": 10, "X": -10}.get(cell, -1)
    return r*C + c, reward, cell in "GX"

def pick(Q, s, e):                   # epsilon-greedy choice
    if rng.random() < e: return int(rng.integers(4))
    return int(Q[s].argmax())

def learn(sarsa, alpha=0.2, gamma=0.95, episodes=2000):
    Q = np.zeros((R*C, 4))
    for ep in range(episodes):
        e = max(0.05, 0.995**ep)     # explore less and less
        s, a, end = 0, pick(Q, 0, e), False
        while not end:
            s2, r, end = step(s, a)
            a2 = pick(Q, s2, e)
            next_ = Q[s2, a2] if sarsa else Q[s2].max()
            target = r + (0 if end else gamma*next_)
            Q[s, a] += alpha*(target - Q[s, a])
            s, a = s2, a2
    return Q

for name, flag in (("Q-learning", False), ("SARSA", True)):
    Q = learn(flag)
    print(name, " value of the start:", round(Q[0].max(), 2))
    for r in range(R):
        row = [w if w in "XG" else "^v<>"[Q[r*C + c].argmax()]
               for c, w in enumerate(world[r])]
        print("  ", *row)
