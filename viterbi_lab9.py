# Viterbi Algorithm for HMM-based Phoneme Decoding (Word: "hello")

import numpy as np

# States
states = ['h', 'e', 'l', 'o']

# Observations
observations = ['O1', 'O2', 'O3', 'O4']
obs_seq = [0, 1, 2, 3]  # corresponding indices

# Transition Probability Matrix A
A = np.array([
    [0.6, 0.4, 0.0, 0.0],
    [0.0, 0.7, 0.3, 0.0],
    [0.0, 0.0, 0.8, 0.2],
    [0.0, 0.0, 0.0, 1.0]
])

# Emission Probability Matrix B
B = np.array([
    [0.8, 0.1, 0.1, 0.0],
    [0.0, 0.7, 0.2, 0.1],
    [0.0, 0.0, 0.9, 0.1],
    [0.0, 0.0, 0.0, 1.0]
])

# Initial Probabilities π
pi = np.array([1.0, 0.0, 0.0, 0.0])

def viterbi(obs, A, B, pi):
    n_states = A.shape[0]
    T = len(obs)

    # DP arrays
    dp = np.zeros((n_states, T))
    ptr = np.zeros((n_states, T), dtype=int)

    # Initialization
    dp[:, 0] = pi * B[:, obs[0]]

    # Recursion
    for t in range(1, T):
        for s in range(n_states):
            prob = dp[:, t-1] * A[:, s] * B[s, obs[t]]
            ptr[s, t] = np.argmax(prob)
            dp[s, t] = np.max(prob)

    # Termination
    best_last_state = np.argmax(dp[:, -1])
    best_prob = dp[best_last_state, -1]

    # Backtracking
    best_path = [best_last_state]
    for t in range(T-1, 0, -1):
        best_path.insert(0, ptr[best_path[0], t])

    best_path_states = [states[i] for i in best_path]
    return best_path_states, best_prob


if __name__ == "__main__":
    path, prob = viterbi(obs_seq, A, B, pi)
    print("Most likely phoneme sequence:", path)
    print("Probability:", prob)
