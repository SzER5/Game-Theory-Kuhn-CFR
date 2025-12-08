import random


class KuhnNode:
    def __init__(self, info_set, num_actions):
        
        self.info_set = info_set
        self.num_actions = num_actions

        # Cumulative regret for each action
        self.regret_sum = [0.0] * num_actions
        # Cumulative strategy for each action 
        self.strategy_sum = [0.0] * num_actions

    def get_strategy(self, reach_prob):
        
        # Regret matching
        positive_regrets = [max(r, 0.0) for r in self.regret_sum]
        normalizing_sum = sum(positive_regrets)

        if normalizing_sum > 0.0:
            strategy = [r / normalizing_sum for r in positive_regrets]
        else:
            # Uniform strategy
            strategy = [1.0 / self.num_actions] * self.num_actions

        # Accumulate the strategy for later averaging
        for i in range(self.num_actions):
            self.strategy_sum[i] += reach_prob * strategy[i]

        return strategy

    def get_average_strategy(self):
       
        normalizing_sum = sum(self.strategy_sum)
        if normalizing_sum > 0.0:
            return [s / normalizing_sum for s in self.strategy_sum]
        else:
            # If never visited, fall back to uniform
            return [1.0 / self.num_actions] * self.num_actions

node_map = {}


def available_actions(history):
  
    if history == "":
        
        return ["x", "b"]          
    if history == "x":
        
        return ["x", "b"]          
    if history == "b":
        
        return ["f", "c"]          
    if history == "xb":
        
        return ["f", "c"]         

    
    raise ValueError(f"No actions available at terminal history '{history}'")


def is_terminal(history):
    
    return history in ("xx", "bf", "xbf", "bc", "xbc")


def terminal_utility(history, cards):
    
    p0_card, p1_card = cards

    if history == "xx":
        
        return 1.0 if p0_card > p1_card else -1.0

    if history == "bf":
        
        return 1.0

    if history == "xbf":
        
        return -1.0

    if history == "bc" or history == "xbc":
        
        return 2.0 if p0_card > p1_card else -2.0

    raise ValueError(f"Invalid terminal history '{history}'")


def cfr(cards, history, p0, p1):
   
    if is_terminal(history):
        return terminal_utility(history, cards)

    
    plays = len(history)
    player = plays % 2  

    
    actions = available_actions(history)

    
    info_set = f"{cards[player]}{history}"

    
    node = node_map.get(info_set)
    if node is None:
        node = KuhnNode(info_set, len(actions))
        node_map[info_set] = node

    
    reach_prob = p0 if player == 0 else p1
    strategy = node.get_strategy(reach_prob)

    # Recursively compute the utility 
    util = [0.0] * len(actions)
    node_util = 0.0

    for i, a in enumerate(actions):
        next_history = history + a
        if player == 0:
            util[i] = cfr(cards, next_history, p0 * strategy[i], p1)
        else:
            util[i] = cfr(cards, next_history, p0, p1 * strategy[i])

        node_util += strategy[i] * util[i]

    # Counterfactual regret update for the current player.
   
    opponent_reach = p1 if player == 0 else p0
    for i in range(len(actions)):
        regret = util[i] - node_util
        if player == 1:
            regret = -regret  
        node.regret_sum[i] += opponent_reach * regret

    return node_util


def train(iterations=100000, seed=None):
    
    global node_map
    node_map = {}

    if seed is not None:
        random.seed(seed)

    deck = [1, 2, 3]

    for _ in range(iterations):
        
        cards = random.sample(deck, 2)
        
        cfr(cards, "", 1.0, 1.0)

    return node_map


# Output
if __name__ == "__main__":
    nodes = train(iterations=10000000, seed=42)

    
    for key in sorted(nodes.keys()):
        print(key, nodes[key].get_average_strategy())
