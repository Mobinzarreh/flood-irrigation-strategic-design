"""Numbers as printed in the paper, for comparison with what the code computes."""

TOPOLOGY_ORDER = ("Linear", "Tree", "Bus", "Star")

# Table 1: payoff of each player by strategy profile ("C" collaborate, "I" independent).
TABLE1 = {
    # (player, profile): {topology: payoff}
    (1, "I1,I2,I3"): dict.fromkeys(TOPOLOGY_ORDER, 5769),
    (1, "C1,I2,I3"): {"Linear": 4180, "Tree": 4180, "Bus": 4180, "Star": 4180},
    (1, "C1,C2,I3"): {"Linear": 9546, "Tree": 9548, "Bus": 10076, "Star": 9553},
    (1, "C1,I2,C3"): {"Linear": 9026, "Tree": 9548, "Bus": 9553, "Star": 9553},
    (1, "C1,C2,C3"): {"Linear": 11143, "Tree": 11062, "Bus": 11524, "Star": 11181},
    (2, "I1,I2,I3"): dict.fromkeys(TOPOLOGY_ORDER, 5769),
    (2, "I1,C2,I3"): {"Linear": 3057, "Tree": 2945, "Bus": 4180, "Star": 4180},
    (2, "C1,C2,I3"): {"Linear": 9546, "Tree": 9444, "Bus": 10076, "Star": 9553},
    (2, "I1,C2,C3"): {"Linear": 9026, "Tree": 8923, "Bus": 9553, "Star": 9553},
    (2, "C1,C2,C3"): {"Linear": 11143, "Tree": 11062, "Bus": 11524, "Star": 11181},
    (3, "I1,I2,I3"): dict.fromkeys(TOPOLOGY_ORDER, 5769),
    (3, "I1,I2,C3"): {"Linear": 1934, "Tree": 2945, "Bus": 3057, "Star": 4180},
    (3, "C1,I2,C3"): {"Linear": 9026, "Tree": 9444, "Bus": 9553, "Star": 9553},
    (3, "I1,C2,C3"): {"Linear": 9026, "Tree": 8923, "Bus": 9553, "Star": 9553},
    (3, "C1,C2,C3"): {"Linear": 11143, "Tree": 11062, "Bus": 11524, "Star": 11181},
}

# Table 2, by topology.
TABLE2 = {
    "Linear": {"u1": 0.228, "u2": 0.335, "u3": 0.416, "a12": 0.538, "a13": 0.462, "a21": 0.532, "a23": 0.468,
               "a31": 0.5, "a32": 0.5, "w1": 0.340, "w2": 0.342, "w3": 0.317, "R": -0.756},
    "Tree": {"u1": 0.230, "u2": 0.347, "u3": 0.347, "a12": 0.5, "a13": 0.5, "a21": 0.532, "a23": 0.467,
             "a31": 0.532, "a32": 0.467, "w1": 0.347, "w2": 0.326, "w3": 0.326, "R": -0.829},
    "Bus": {"u1": 0.216, "u2": 0.216, "u3": 0.320, "a12": 0.536, "a13": 0.464, "a21": 0.536, "a23": 0.464,
            "a31": 0.5, "a32": 0.5, "w1": 0.342, "w2": 0.342, "w3": 0.317, "R": -1.118},
    "Star": {"u1": 0.228, "u2": 0.228, "u3": 0.228, "a12": 0.5, "a13": 0.5, "a21": 0.5, "a23": 0.5,
             "a31": 0.5, "a32": 0.5, "w1": 0.333, "w2": 0.333, "w3": 0.333, "R": -1.218},
}

# Fig. 5: expected probability of collaboration from the simulation, and the reported correlation.
FIG5_EXPECTED_COLLABORATION = {"Linear": 0.93, "Tree": 0.94, "Bus": 0.96, "Star": 0.97}
FIG5_PEARSON_R = -0.995
FIG5_P_VALUE = 0.005
