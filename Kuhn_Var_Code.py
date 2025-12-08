import random


class Node:
    

    def __init__(self, info_set: str, num_actions: int):
        self.info_set = info_set
        self.num_actions = num_actions

        # Cumulative regret for each action
        self.regret_sum = [0.0] * num_actions
        # Cumulative strategy for each action 
        self.strategy_sum = [0.0] * num_actions

    def get_strategy(self, reach_prob: float):
        
        # Regret matching
        positive_regrets = [max(r, 0.0) for r in self.regret_sum]
        normalizing_sum = sum(positive_regrets)

        if normalizing_sum > 0.0:
            strategy = [r / normalizing_sum for r in positive_regrets]
        else:
            
            strategy = [1.0 / self.num_actions] * self.num_actions

        
        for i in range(self.num_actions):
            self.strategy_sum[i] += reach_prob * strategy[i]

        return strategy

    def get_average_strategy(self):
        
        normalizing_sum = sum(self.strategy_sum)
        if normalizing_sum > 0.0:
            return [s / normalizing_sum for s in self.strategy_sum]
        else:
            return [1.0 / self.num_actions] * self.num_actions



node_map = {}


def available_actions(history: str):
    
    if history == "":
        return ["f", "c", "r"]
    if history == "c":
        return ["x", "r"]
    if history == "cr":
        return ["f", "c"]
    if history == "r":
        return ["f", "c"]

    # All other histories are terminal
    raise ValueError(f"No actions defined for non-terminal history '{history}'.")


def is_terminal(history: str) -> bool:
    
    return history in ("f", "cx", "crf", "crc", "rf", "rc")


def terminal_utility(history: str, cards):
    
    sb_card, bb_card = cards

    
    def showdown(win_amount, lose_amount):
        return win_amount if sb_card > bb_card else lose_amount

    if history == "f":
        
        return -1.0

    if history == "cx":
        
        return showdown(+2.0, -2.0)

    if history == "crf":
        
        return -2.0

    if history == "crc":
        
        return showdown(+4.0, -4.0)

    if history == "rf":
        
        return +2.0

    if history == "rc":
        
        return showdown(+4.0, -4.0)

    raise ValueError(f"Invalid terminal history '{history}'.")


def cfr(cards, history: str, p0: float, p1: float) -> float:
    
    if is_terminal(history):
        return terminal_utility(history, cards)

    
    plays = len(history)
    player = plays % 2  

    
    actions = available_actions(history)

    
    card = cards[player]
    info_set = f"{card}{history}"

    
    node = node_map.get(info_set)
    if node is None:
        node = Node(info_set, len(actions))
        node_map[info_set] = node

    
    reach_prob = p0 if player == 0 else p1
    strategy = node.get_strategy(reach_prob)

    
    util = [0.0] * len(actions)
    node_util = 0.0

    for i, a in enumerate(actions):
        next_history = history + a
        if player == 0:
            util[i] = cfr(cards, next_history, p0 * strategy[i], p1)
        else:
            util[i] = cfr(cards, next_history, p0, p1 * strategy[i])

        node_util += strategy[i] * util[i]

    
    opponent_reach = p1 if player == 0 else p0
    for i in range(len(actions)):
        regret = util[i] - node_util
        
        if player == 1:
            regret = -regret
        node.regret_sum[i] += opponent_reach * regret

    return node_util


def train(iterations: int = 200000, seed: int | None = None):
    
    global node_map
    node_map = {}

    if seed is not None:
        random.seed(seed)

    deck = [1, 2, 3]

    for _ in range(iterations):
        
        cards = random.sample(deck, 2)
        
        cfr(cards, "", 1.0, 1.0)

    return node_map


if __name__ == "__main__":
    
    nodes = train(iterations=10000000, seed=42)

    
    for key in sorted(nodes.keys()):
        print(key, nodes[key].get_average_strategy())

def eval_with_average_strategy(nodes, cards, history=""):
    
    if is_terminal(history):
        return terminal_utility(history, cards)

    player = len(history) % 2  
    actions = available_actions(history)
    info_set = f"{cards[player]}{history}"

    
    node = nodes.get(info_set)
    if node is None:
        strat = [1.0 / len(actions)] * len(actions)
    else:
        strat = node.get_average_strategy()

    ev = 0.0
    for p, a in zip(strat, actions):
        ev += p * eval_with_average_strategy(nodes, cards, history + a)
    return ev


def compute_game_ev(nodes):
    deck = [1, 2, 3]
    deals = []
    for i in range(len(deck)):
        for j in range(len(deck)):
            if i != j:
                deals.append([deck[i], deck[j]])
    
    prob = 1.0 / len(deals)

    sb_ev = 0.0
    for cards in deals:
        sb_ev += prob * eval_with_average_strategy(nodes, cards, "")

    bb_ev = -sb_ev  
    return sb_ev, bb_ev


if __name__ == "__main__":
    nodes = train(iterations=10000000, seed=42)

    
    for key in sorted(nodes.keys()):
        print(key, nodes[key].get_average_strategy())

    
    sb_ev_code, bb_ev_code = compute_game_ev(nodes)

    
    sb_ev_bb = sb_ev_code / 2.0
    bb_ev_bb = bb_ev_code / 2.0

    print("\n=== EV (net of blinds) ===")
    print(f"SB EV (BB units):   {sb_ev_bb}")
    print(f"BB EV (BB units):   {bb_ev_bb}")

