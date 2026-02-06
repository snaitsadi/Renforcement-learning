"""
train.py
Script d'entraînement et d'évaluation pour Corridor.

- Entraînement Q-learning tabulaire (corrigé jeu à 2 joueurs)
- Graphiques (déjà demandé dans extensions visualisation)
- Sauvegarde my_agent_trained.pkl
- Extension optionnelle: entraînement DQN (si torch disponible)
"""

from __future__ import annotations

import random
from typing import Dict, Any, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from corridor import Corridor
from my_agent import MyAgent, QLearningAgent

from corridor_starter import RandomAgent, GreedyPathAgent, play_game

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


# =========================
#  UTIL: VISUALISATION TRAJECTOIRE
# =========================

def plot_trajectory(history: List[Dict[str, Any]], filename: str = "trajectory.png") -> None:
    """
    Visualisation simple des trajectoires (positions au fil du temps).
    Suppose que corridor_starter.play_game enregistre obs avant/après (voir corridor_starter final).
    """
    p1 = []
    p2 = []
    for step in history:
        o = step.get("obs_before")
        if not o:
            continue
        p1.append(o["p1"])
        p2.append(o["p2"])

    if not p1:
        print("Pas assez d'infos de trajectoire pour tracer.")
        return

    xs1 = [c for (r, c) in p1]
    ys1 = [r for (r, c) in p1]
    xs2 = [c for (r, c) in p2]
    ys2 = [r for (r, c) in p2]

    plt.figure(figsize=(6, 6))
    plt.plot(xs1, ys1, marker="o", label="P1")
    plt.plot(xs2, ys2, marker="o", label="P2")
    plt.gca().invert_yaxis()
    plt.title("Trajectoires (positions) au fil du temps")
    plt.xlabel("Colonne")
    plt.ylabel("Ligne")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


# =========================
#  TRAIN Q-LEARNING
# =========================

def train_agent(
    agent: QLearningAgent,
    opponent,
    env_size: int = 5,
    walls_per_player: int = 5,
    episodes: int = 2000,
    eval_interval: int = 100
) -> Dict[str, Any]:
    """
    Entraîne un agent RL contre un adversaire.
    Correction 2 joueurs:
    - l'update Q se fait uniquement quand on revient au tour de l'agent (ou terminal).
    """

    print("=== DÉBUT ENTRAÎNEMENT ===")
    print(f"Plateau: {env_size}x{env_size}, murs/joueur: {walls_per_player}")
    print(f"Épisodes: {episodes}")
    print(f"Hyperparamètres: alpha={agent.alpha}, gamma={agent.gamma}, epsilon={agent.epsilon}")

    stats = {
        "episodes": [],
        "win_rates": [],
        "avg_rewards": [],
        "epsilon_values": [],
        "q_table_sizes": [],
        "game_lengths": [],
    }

    for episode in tqdm(range(episodes), desc="Entraînement"):
        env = Corridor(N=env_size, walls_per_player=walls_per_player)
        obs = env.reset()
        done = False

        # Alternance qui commence
        if episode % 2 == 0:
            agents = {1: agent, 2: opponent}
            agent_player = 1
        else:
            agents = {1: opponent, 2: agent}
            agent_player = 2

        episode_reward = 0.0
        episode_moves = 0

        while not done and episode_moves < 200:
            current_player = obs["to_play"]
            current_agent = agents[current_player]

            legal_actions = env.legal_actions()
            if not legal_actions:
                # devrait rarement arriver; traite comme nul
                break

            # Choisir action
            action = current_agent.select_action(env, obs)

            # Appliquer action
            prev_obs = obs
            next_obs, reward, done, info = env.step(action)
            episode_moves += 1

            # Reward shaping (uniquement pour l'agent RL)
            shaped_reward = 0.0
            if current_agent == agent:
                if done:
                    if info.get("winner") == agent_player:
                        shaped_reward = 1.0
                        agent.training_stats["wins"] += 1
                    else:
                        shaped_reward = -1.0
                        agent.training_stats["losses"] += 1
                else:
                    # encourager avancer vers objectif
                    target_row = (env.N - 1) if agent_player == 1 else 0
                    before_pos = prev_obs["p1"] if agent_player == 1 else prev_obs["p2"]
                    after_pos = next_obs["p1"] if agent_player == 1 else next_obs["p2"]
                    old_dist = abs(before_pos[0] - target_row)
                    new_dist = abs(after_pos[0] - target_row)
                    shaped_reward = 0.1 * (old_dist - new_dist)

                    # bonus si le coup est un mur qui augmente la distance adverse (optionnel mais utile)
                    if action[0] == "W":
                        opp = 2 if agent_player == 1 else 1
                        d_before = env.clone().shortest_path_length(opp)  # approximatif
                        # d_before peut être None; on protège
                        if d_before is None:
                            d_before = env.N * 2
                        # On estime l'effet mur via clone avant-après (coût acceptable sur petits plateaux)
                        env_tmp = env.clone()
                        # env.step déjà appliqué dans env; ici clone de "après" = env_tmp, pas besoin
                        d_after = env.shortest_path_length(opp)
                        if d_after is None:
                            d_after = env.N * 2
                        inc = d_after - d_before
                        if inc > 0:
                            shaped_reward += 0.05 * inc

                episode_reward += shaped_reward

                # Update correct (quand retour au tour agent ou terminal)
                agent.maybe_update_after_step(
                    prev_obs=prev_obs,
                    action=action,
                    next_obs=next_obs,
                    done=done,
                    info=info,
                    agent_player_id=agent_player,
                    shaped_reward=shaped_reward,
                    env=env,
                )

            obs = next_obs

        # stats globales
        agent.training_stats["episodes"] += 1
        agent.training_stats["total_reward"] += episode_reward
        agent.training_stats["game_lengths"].append(episode_moves)
        if not done:
            agent.training_stats["draws"] += 1

        agent.decay_epsilon()

        # évaluation périodique
        if (episode + 1) % eval_interval == 0:
            eval_results = evaluate_agent(agent, opponent, env_size, walls_per_player, n_games=30)
            stats["episodes"].append(episode + 1)
            stats["win_rates"].append(eval_results["win_rate"])
            stats["avg_rewards"].append(episode_reward / max(1, episode_moves))
            stats["epsilon_values"].append(agent.epsilon)
            stats["q_table_sizes"].append(len(agent.q_table))
            last50 = agent.training_stats["game_lengths"][-50:]
            stats["game_lengths"].append(float(np.mean(last50)) if last50 else 0.0)

            print(f"\nÉpisode {episode+1}")
            print(f"  Win rate: {eval_results['win_rate']:.1f}%")
            print(f"  Epsilon : {agent.epsilon:.3f}")
            print(f"  Q-table : {len(agent.q_table)} états")
            print(f"  Longueur moy (50): {stats['game_lengths'][-1]:.1f}")

    agent.save("my_agent_trained.pkl")
    print("=== ENTRAÎNEMENT TERMINÉ ===")
    print("Agent sauvegardé : my_agent_trained.pkl")
    return stats


def evaluate_agent(agent1, agent2, env_size: int = 5,
                   walls_per_player: int = 5, n_games: int = 50):

    env = Corridor(N=env_size, walls_per_player=walls_per_player)

    results = {
        "agent1_wins": 0,
        "agent2_wins": 0,
        "draws": 0,
        "game_lengths": []
    }

    for game in range(n_games):
        if game % 2 == 0:
            a1, a2 = agent1, agent2
        else:
            a1, a2 = agent2, agent1

        outcome = play_game(env, a1, a2, render=False, max_moves=200)
        results["game_lengths"].append(outcome["move_count"])
        winner = outcome["winner"]

        if winner == 1:
            if game % 2 == 0:
                results["agent1_wins"] += 1
            else:
                results["agent2_wins"] += 1
        elif winner == 2:
            if game % 2 == 0:
                results["agent2_wins"] += 1
            else:
                results["agent1_wins"] += 1
        else:
            results["draws"] += 1

    total = results["agent1_wins"] + results["agent2_wins"] + results["draws"]
    results["win_rate"] = (results["agent1_wins"] / total * 100) if total > 0 else 0
    results["avg_length"] = (
        sum(results["game_lengths"]) / len(results["game_lengths"])
        if results["game_lengths"] else 0
    )

    return results


def plot_training_results(stats: Dict[str, Any], filename: str = "training_results.png") -> None:
    """
    Graphiques demandés (visualisation).
    """
    if not stats["episodes"]:
        print("Aucune donnée à tracer.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(stats["episodes"], stats["win_rates"])
    plt.title("Taux de victoire (%) pendant l'entraînement")
    plt.xlabel("Épisodes")
    plt.ylabel("Win rate (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(stats["episodes"], stats["epsilon_values"])
    plt.title("Décroissance d'epsilon")
    plt.xlabel("Épisodes")
    plt.ylabel("Epsilon")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("epsilon_" + filename, dpi=150)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(stats["episodes"], stats["q_table_sizes"])
    plt.title("Taille de la Q-table")
    plt.xlabel("Épisodes")
    plt.ylabel("Nombre d'états")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("qtable_" + filename, dpi=150)
    plt.show()


def run_complete_training() -> None:
    """
    Entraînement complet sur plusieurs tailles (comme ton script),
    avec code robuste et reproductible.
    """
    print("=" * 60)
    print("ENTRAÎNEMENT COMPLET - PROJET CORRIDOR RL")
    print("=" * 60)

    for size, walls in [(5, 5), (7, 7)]:
        print("\n" + "=" * 40)
        print(f"Phase: entraînement sur plateau {size}x{size}")
        print("=" * 40)

        agent = MyAgent(
            name=f"MyAgent_{size}x{size}",
            use_trained=False,
            alpha=0.1,
            gamma=0.95,
            epsilon=0.3,
            epsilon_decay=0.999,
            min_epsilon=0.05,
        )

        opponent = RandomAgent(name="RandomOpponent")
        stats = train_agent(
            agent=agent,
            opponent=opponent,
            env_size=size,
            walls_per_player=walls,
            episodes=1000 if size == 5 else 600,
            eval_interval=50,
        )

        plot_training_results(stats, filename=f"training_results_{size}x{size}.png")

        print("\nÉvaluation finale:")
        for opp_name, opp_agent in [
            ("Random", RandomAgent(name="Random")),
            ("Greedy", GreedyPathAgent(name="Greedy", wall_prob=0.1)),
        ]:
            res = evaluate_agent(agent, opp_agent, env_size=size, walls_per_player=walls, n_games=40)
            print(f"  vs {opp_name}: win rate = {res['win_rate']:.1f}% ; avg length = {res['avg_length']:.1f}")

    print("\n" + "=" * 60)
    print("TERMINÉ")
    print("=" * 60)


if __name__ == "__main__":
    run_complete_training()
