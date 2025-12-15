import numpy as np
import math
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI()
choose = math.comb

ITERATIONS = 1000


def deuce(p):
    return p**2 / (p**2 + (1 - p)**2)


def clash(p, pts_to_reach, adv):
    p_deuce = deuce(p)
    prob_wins = 0

    for i in range(pts_to_reach):
        prob_wins += (
            p ** pts_to_reach
            * (1 - p) ** i
            * choose(pts_to_reach + i - 1, i)
        )

    if adv:
        prob_wins = (
            prob_wins
            - p**pts_to_reach * (1 - p)**(pts_to_reach - 1)
            * choose(2 * pts_to_reach - 2, pts_to_reach - 1)
            + p**(pts_to_reach - 1) * (1 - p)**(pts_to_reach - 1)
            * choose(2 * pts_to_reach - 2, pts_to_reach - 1)
            * p_deuce
        )

    return prob_wins


def game(p):
    return clash(p, 4, True)


def tie_break(p, pts_to_reach, adv):
    return clash(p, pts_to_reach, adv)


def set_probability(prob_wins_pt, tb_pts, adv_tb):
    p = game(prob_wins_pt)
    p_tie = tie_break(prob_wins_pt, tb_pts, adv_tb)

    trans = np.zeros((41, 41), dtype=np.float64)

    for i in range(30):
        trans[i, i + 6] = p

    for i in range(35):
        if (i + 1) % 6 == 0:
            trans[i, 40] = 1 - p
        else:
            trans[i, i + 1] = 1 - p

    for i in range(5):
        trans[30 + i, 39] = p

    trans[35, 36] = p
    trans[37, 38] = p
    trans[36, 39] = p

    trans[35, 37] = 1 - p
    trans[36, 38] = 1 - p
    trans[37, 40] = 1 - p

    trans[39, 39] = 1
    trans[40, 40] = 1

    trans[38, 39] = p_tie
    trans[38, 40] = 1 - p_tie

    return np.linalg.matrix_power(trans, ITERATIONS)[0, 39]


def match_probability(form_player, form_generic, sets_to_win, tb_pts, adv_tb):
    if form_player <= 0 and form_generic <= 0:
        return 0.0

    prob_point = form_player / (form_player + form_generic)
    prob_set = set_probability(prob_point, tb_pts, adv_tb)
    prob_match = clash(prob_set, sets_to_win, False)

    return round(100 * prob_match, 4)


class BatchRequest(BaseModel):
    forms: List[float]
    generic_form: float
    sets_to_win: int
    tb_pts: int
    adv_tb: bool


@app.post("/match_batch")
def compute_batch(req: BatchRequest):
    results = []

    for f in req.forms:
        results.append(
            match_probability(
                f,
                req.generic_form,
                req.sets_to_win,
                req.tb_pts,
                req.adv_tb
            )
        )

    return {"results": results}