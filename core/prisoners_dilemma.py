import numpy as np
import pandas as pd

DEFAULT_PAYOFFS = {
    ("C", "C"): (3, 3),
    ("C", "D"): (0, 5),
    ("D", "C"): (5, 0),
    ("D", "D"): (1, 1),
}


class Strategy:
    name = "Base"
    description = ""
    color = "#888888"

    def move(self, my_history: list, opp_history: list) -> str:
        return "C"

    def reset(self):
        pass


class AlwaysCooperate(Strategy):
    name = "Always Cooperate"
    description = "Always cooperates. Exploitable but maximizes joint welfare."
    color = "#10b981"

    def move(self, my_history, opp_history):
        return "C"


class AlwaysDefect(Strategy):
    name = "Always Defect"
    description = "Always defects. Exploits cooperators but punished by itself."
    color = "#ef4444"

    def move(self, my_history, opp_history):
        return "D"


class TitForTat(Strategy):
    name = "Tit for Tat"
    description = "Cooperates first, then mirrors opponent's last move. Nice, retaliatory, forgiving."
    color = "#3b82f6"

    def move(self, my_history, opp_history):
        return "C" if not opp_history else opp_history[-1]


class TitForTwoTats(Strategy):
    name = "Tit for Two Tats"
    description = "Defects only after opponent defects twice consecutively."
    color = "#6366f1"

    def move(self, my_history, opp_history):
        if len(opp_history) < 2:
            return "C"
        return "D" if opp_history[-1] == "D" and opp_history[-2] == "D" else "C"


class GrimTrigger(Strategy):
    name = "Grim Trigger"
    description = "Cooperates until first defection, then always defects forever."
    color = "#dc2626"

    def __init__(self):
        self.triggered = False

    def reset(self):
        self.triggered = False

    def move(self, my_history, opp_history):
        if "D" in opp_history:
            self.triggered = True
        return "D" if self.triggered else "C"


class Pavlov(Strategy):
    name = "Pavlov"
    description = "Win-stay, lose-shift. Repeats last move if payoff was good."
    color = "#f59e0b"

    def move(self, my_history, opp_history):
        if not my_history:
            return "C"
        last_payoff = DEFAULT_PAYOFFS[(my_history[-1], opp_history[-1])][0]
        return my_history[-1] if last_payoff >= 3 else ("D" if my_history[-1] == "C" else "C")


class RandomStrategy(Strategy):
    name = "Random"
    description = "Cooperates or defects with 50/50 probability each round."
    color = "#9ca3af"

    def move(self, my_history, opp_history):
        return "C" if np.random.random() < 0.5 else "D"


class SuspiciousTFT(Strategy):
    name = "Suspicious TFT"
    description = "Starts with defection, then copies opponent (TFT from round 2)."
    color = "#f97316"

    def move(self, my_history, opp_history):
        if not opp_history:
            return "D"
        return opp_history[-1]


class GenerousTFT(Strategy):
    name = "Generous TFT"
    description = "TFT but occasionally forgives defection (10% chance). More noise-robust."
    color = "#22c55e"

    def move(self, my_history, opp_history):
        if not opp_history:
            return "C"
        if opp_history[-1] == "D" and np.random.random() > 0.1:
            return "D"
        return "C"


class Gradual(Strategy):
    name = "Gradual"
    description = "Defects k times after kth provocation, then cooperates twice to signal peace."
    color = "#a855f7"

    def __init__(self):
        self.provocation_count = 0
        self.defect_remaining = 0
        self.cooperate_remaining = 0

    def reset(self):
        self.provocation_count = 0
        self.defect_remaining = 0
        self.cooperate_remaining = 0

    def move(self, my_history, opp_history):
        if opp_history and opp_history[-1] == "D":
            if not my_history or my_history[-1] != "D" or self.defect_remaining == 0:
                self.provocation_count += 1
                self.defect_remaining = self.provocation_count
                self.cooperate_remaining = 0
        if self.defect_remaining > 0:
            self.defect_remaining -= 1
            if self.defect_remaining == 0:
                self.cooperate_remaining = 2
            return "D"
        if self.cooperate_remaining > 0:
            self.cooperate_remaining -= 1
            return "C"
        return "C"


STRATEGIES = [
    AlwaysCooperate, AlwaysDefect, TitForTat, TitForTwoTats,
    GrimTrigger, Pavlov, RandomStrategy, SuspiciousTFT, GenerousTFT, Gradual
]


def play_match(strategy_a: Strategy, strategy_b: Strategy, n_rounds: int,
               payoffs: dict = None, noise: float = 0.0) -> dict:
    if payoffs is None:
        payoffs = DEFAULT_PAYOFFS
    strategy_a.reset()
    strategy_b.reset()
    moves_a, moves_b = [], []
    scores_a, scores_b = [], []

    for _ in range(n_rounds):
        ma = strategy_a.move(moves_a.copy(), moves_b.copy())
        mb = strategy_b.move(moves_b.copy(), moves_a.copy())
        if noise > 0:
            if np.random.random() < noise:
                ma = "D" if ma == "C" else "C"
            if np.random.random() < noise:
                mb = "D" if mb == "C" else "C"
        sa, sb = payoffs[(ma, mb)]
        moves_a.append(ma)
        moves_b.append(mb)
        scores_a.append(sa)
        scores_b.append(sb)

    return {
        "moves_a": moves_a, "moves_b": moves_b,
        "scores_a": scores_a, "scores_b": scores_b,
        "total_a": sum(scores_a), "total_b": sum(scores_b),
        "cooperation_rate_a": moves_a.count("C") / n_rounds,
        "cooperation_rate_b": moves_b.count("C") / n_rounds,
    }


def run_tournament(strategies, n_rounds: int = 200, n_repetitions: int = 3,
                   payoffs=None, noise: float = 0.0) -> dict:
    if payoffs is None:
        payoffs = DEFAULT_PAYOFFS
    names = [s.name for s in strategies]
    score_matrix = pd.DataFrame(0.0, index=names, columns=names)
    coop_matrix = pd.DataFrame(0.0, index=names, columns=names)
    match_histories = {}

    for sa in strategies:
        for sb in strategies:
            total_a, coop_a = 0, 0.0
            last_match = None
            for _ in range(n_repetitions):
                match = play_match(sa, sb, n_rounds, payoffs, noise)
                total_a += match["total_a"]
                coop_a += match["cooperation_rate_a"]
                last_match = match
            score_matrix.loc[sa.name, sb.name] = total_a / n_repetitions
            coop_matrix.loc[sa.name, sb.name] = coop_a / n_repetitions
            if sa.name != sb.name and last_match:
                match_histories[(sa.name, sb.name)] = last_match

    total_scores = score_matrix.sum(axis=1).sort_values(ascending=False)
    return {
        "scores": score_matrix,
        "rankings": total_scores,
        "cooperation_matrix": coop_matrix,
        "match_histories": match_histories,
    }


def evolutionary_tournament(initial_population: dict, n_generations: int,
                             n_rounds_per_match: int, payoffs=None) -> list:
    if payoffs is None:
        payoffs = DEFAULT_PAYOFFS
    strategy_map = {S.name: S for S in STRATEGIES}
    history = [dict(initial_population)]
    population = {k: v for k, v in initial_population.items() if v > 0}

    for _ in range(n_generations):
        names = list(population.keys())
        if not names:
            break
        instances = {name: strategy_map[name]() for name in names if name in strategy_map}
        fitness = {name: 0.0 for name in names}

        for name_a in names:
            for name_b in names:
                if name_a not in instances or name_b not in instances:
                    continue
                sa = strategy_map[name_a]()
                sb = strategy_map[name_b]()
                match = play_match(sa, sb, n_rounds_per_match, payoffs)
                fitness[name_a] += match["total_a"] * population.get(name_b, 0)

        total_fitness = sum(fitness.values())
        if total_fitness == 0:
            break
        total_pop = sum(population.values())
        new_pop = {}
        for name in names:
            new_count = round(total_pop * fitness[name] / total_fitness)
            if new_count > 0:
                new_pop[name] = new_count
        population = new_pop
        history.append(dict(population))

    return history
