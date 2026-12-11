import json

import numpy as np


def load_gs_T_world(path):
    gs_T_world = json.loads(path.read_text())["gs_T_world"]
    return np.array(gs_T_world["rotation"]), np.array(gs_T_world["translation"]), gs_T_world["scale"]


def model_to_world(points, R, t, s):
    return (points / s - t) @ R
