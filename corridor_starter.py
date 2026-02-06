"""
corridor_starter.py
Point d'entrée principal du projet Corridor RL.
Menu + évaluation + benchmark.

Ne modifie pas corridor.py (fichier du prof).
"""

from __future__ import annotations

import random
from typing import Dict, Tuple, Any, List

from corridor import Corridor, Action


# =======================
# 1) AGENTS DE BASE
# =======================

class BaseAgent:
    """Interface minimale : implémente select_action(env, obs)."""
    def __init__(self, name: str = "BaseAgent", seed: int | None = None):
        self.name = name
        if seed is not None:
            random.seed(seed)

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        raise NotImplementedError


class RandomAgent(BaseAgent):
    """Agent aléatoire : choisit uniformément une action légale."""
    def select_action(self, env: Corridor, obs: Dict) -> Action:
        actions = env.legal_actions()
        if not actions:
            raise RuntimeError("Aucune action légale disponible.")
        return random.choice(actions)


class GreedyPathAgent(BaseAgent):
    """
    Heuristique: privilégie les déplacements qui rapprochent le pion de sa ligne but.
    Peut placer un mur rarement (wall_prob).
    """
    def __init__(self, name: str = "GreedyPathAgent", wall_prob: float = 0.0, seed: int | None = None):
        super().__init__(name=name, seed=seed)
        self.wall_prob = wall_prob

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        actions = env.legal_actions()
        if not actions:
            raise RuntimeError("Aucune action légale disponible.")

        me = obs["to_play"]
        target_row = env.N - 1 if me == 1 else 0

        move_actions = [a for a in actions if a[0] == "M"]
        wall_actions = [a for a in actions if a[0] == "W"]

        # éventuellement poser un mur
        if wall_actions and self.wall_prob > 0.0 and random.random() < self.wall_prob:
            return random.choice(wall_actions)

        # choisir le move qui minimise la distance à la cible
        if move_actions:
            def score_move(a: Action) -> int:
                (r, c) = a[1]
                return abs(target_row - r)

            return min(move_actions, key=score_move)

        # fallback
        return random.choice(actions)


# =======================
# 2) BOUCLE DE PARTIE
# =======================

def play_game(
    env: Corridor,
    agent1: BaseAgent,
    agent2: BaseAgent,
    render: bool = False,
    max_moves: int = 500,
    record_obs: bool = True
) -> dict:
    """
    Joue une partie complète entre deux agents.

    record_obs=True : enregistre obs_before / obs_after dans l'historique,
    utile pour visualiser les trajectoires.
    """
    obs = env.reset()
    if render:
        env.render()

    agents = {1: agent1, 2: agent2}
    history: List[dict] = []

    for _ in range(max_moves):
        player = obs["to_play"]
        agent = agents[player]
        action = agent.select_action(env, obs)

        obs_before = obs
        obs, reward, done, info = env.step(action)

        step = {
            "player": player,
            "action": action,
            "reward": reward,
            "done": done,
            "info": info,
        }
        if record_obs:
            step["obs_before"] = obs_before
            step["obs_after"] = obs

        history.append(step)

        if render:
            env.render()

        if done:
            return {"winner": info.get("winner"), "move_count": env.move_count, "history": history}

    return {"winner": None, "move_count": env.move_count, "history": history}


# =======================
# 3) FONCTIONS D'ÉVALUATION
# =======================

def evaluate_agents(agent1: BaseAgent, agent2: BaseAgent, n_games: int = 50, env_size: int = 5) -> Dict[str, Any]:
    env = Corridor(N=env_size, walls_per_player=env_size)
    results = {"agent1_wins": 0, "agent2_wins": 0, "draws": 0, "lengths": []}

    for g in range(n_games):
        a1, a2 = (agent1, agent2) if g % 2 == 0 else (agent2, agent1)
        out = play_game(env, a1, a2, render=False, max_moves=200, record_obs=False)
        results["lengths"].append(out["move_count"])
        winner = out["winner"]

        if g % 2 == 0:
            if winner == 1:
                results["agent1_wins"] += 1
            elif winner == 2:
                results["agent2_wins"] += 1
            else:
                results["draws"] += 1
        else:
            if winner == 1:
                results["agent2_wins"] += 1
            elif winner == 2:
                results["agent1_wins"] += 1
            else:
                results["draws"] += 1

    total = n_games
    results["agent1_win_rate"] = results["agent1_wins"] / total * 100.0
    results["agent2_win_rate"] = results["agent2_wins"] / total * 100.0
    results["draw_rate"] = results["draws"] / total * 100.0
    results["avg_length"] = sum(results["lengths"]) / len(results["lengths"])
    return results


def benchmark_all_agents(n_games: int = 30) -> None:
    print("\n" + "=" * 60)
    print("BENCHMARK COMPLET DES AGENTS")
    print("=" * 60)

    from my_agent import MyAgent  # import local pour éviter circularité

    agents = {
        "Random": RandomAgent("Random"),
        "Greedy": GreedyPathAgent("Greedy", wall_prob=0.1),
        "MyAgent (non entraîné)": MyAgent("MyAgent_Heuristic", use_trained=False),
    }

    try:
        agents["MyAgent (entraîné)"] = MyAgent("MyAgent_Trained", use_trained=True)
    except Exception:
        print("Agent entraîné non disponible (my_agent_trained.pkl absent).")

    names = list(agents.keys())
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            print(f"\n{n1} vs {n2}")
            res = evaluate_agents(agents[n1], agents[n2], n_games=n_games, env_size=5)
            print(f"  Victoires {n1}: {res['agent1_wins']} ({res['agent1_win_rate']:.1f}%)")
            print(f"  Victoires {n2}: {res['agent2_wins']} ({res['agent2_win_rate']:.1f}%)")
            print(f"  Nuls: {res['draws']} ({res['draw_rate']:.1f}%)")
            print(f"  Longueur moyenne: {res['avg_length']:.1f} coups")


# =======================
# 4) MENU PRINCIPAL
# =======================

def main_menu() -> None:
    while True:
        print("\n" + "=" * 60)
        print("PROJET CORRIDOR - APPRENTISSAGE PAR RENFORCEMENT")
        print("=" * 60)
        print("1. Jouer une partie avec rendu")
        print("2. Évaluer agents de base (Random vs Greedy)")
        print("3. Lancer l'entraînement RL")
        print("4. Tester notre agent RL")
        print("5. Benchmark complet de tous les agents")
        print("6. Quitter")
        print("=" * 60)

        choice = input("\nVotre choix (1-6): ").strip()

        if choice == "1":
            size = int(input("Taille du plateau (5, 7, 9): ") or "5")
            walls = int(input(f"Murs par joueur (recommandé: {size}): ") or str(size))

            print("\nChoix des agents:")
            print("1. Random vs Random")
            print("2. Random vs Greedy")
            print("3. Random vs Notre agent (trained)")
            agent_choice = input("Votre choix (1-3): ").strip()

            env = Corridor(N=size, walls_per_player=walls)

            if agent_choice == "1":
                agent1 = RandomAgent("Random1")
                agent2 = RandomAgent("Random2")
            elif agent_choice == "2":
                agent1 = RandomAgent("Random")
                agent2 = GreedyPathAgent("Greedy", wall_prob=0.1)
            elif agent_choice == "3":
                from my_agent import MyAgent
                agent1 = RandomAgent("Random")
                agent2 = MyAgent("MyAgent_Trained", use_trained=True)
            else:
                agent1 = RandomAgent("Random1")
                agent2 = RandomAgent("Random2")

            result = play_game(env, agent1, agent2, render=True, max_moves=200, record_obs=True)
            if result["winner"]:
                winner_agent = agent1.name if result["winner"] == 1 else agent2.name
                print(f"\nGagnant: joueur {result['winner']} ({winner_agent})")
            else:
                print(f"\nMatch nul après {result['move_count']} coups")

            # Visualisation trajectoire (optionnelle)
            try:
                from train import plot_trajectory
                plot_trajectory(result["history"], filename="trajectory.png")
            except Exception:
                pass

        elif choice == "2":
            print("\nÉvaluation Random vs Greedy...")
            env = Corridor(N=5, walls_per_player=5)
            agent1 = RandomAgent(name="Random-1", seed=123)
            agent2 = GreedyPathAgent(name="Greedy-2", wall_prob=0.0, seed=321)

            out = evaluate_agents(agent1, agent2, n_games=30, env_size=5)
            print(f"\nRésultats (30 parties)")
            print(f"Random wins: {out['agent1_wins']} ({out['agent1_win_rate']:.1f}%)")
            print(f"Greedy wins: {out['agent2_wins']} ({out['agent2_win_rate']:.1f}%)")
            print(f"Draws      : {out['draws']} ({out['draw_rate']:.1f}%)")
            print(f"Avg length : {out['avg_length']:.1f} coups")

        elif choice == "3":
            print("\nLancement de l'entraînement RL...")
            from train import run_complete_training
            run_complete_training()

        elif choice == "4":
            print("\nTest de notre agent RL...")
            from my_agent import MyAgent

            trained_agent = MyAgent("MyAgent_Trained", use_trained=True)
            random_agent = RandomAgent("Random_Test")
            greedy_agent = GreedyPathAgent("Greedy_Test", wall_prob=0.1)

            print("\nTest vs Random:")
            res = evaluate_agents(trained_agent, random_agent, n_games=30, env_size=5)
            print(f"  Win rate: {res['agent1_win_rate']:.1f}% ; avg length: {res['avg_length']:.1f}")

            print("\nTest vs Greedy:")
            res = evaluate_agents(trained_agent, greedy_agent, n_games=30, env_size=5)
            print(f"  Win rate: {res['agent1_win_rate']:.1f}% ; avg length: {res['avg_length']:.1f}")

            stats = trained_agent.get_stats()
            print("\nStats agent:")
            print(f"  Q-table size: {stats['q_table_size']}")
            print(f"  Epsilon: {stats['epsilon']:.3f}")
            print(f"  Episodes: {stats['episodes']}")

        elif choice == "5":
            benchmark_all_agents(n_games=20)

        elif choice == "6":
            print("\nFin Au revoir !"
            "n'hésitez pas à rejouer .")
            break

        else:
            print("\nChoix invalide.")

        input("\nAppuyez sur Entrée pour continuer...")


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\nInterrompu.")
    except Exception as e:
        print(f"\nErreur: {e}")
        print("Vérifie la présence des fichiers:")
        print("  - corridor.py (prof)")
        print("  - my_agent.py")
        print("  - train.py")
