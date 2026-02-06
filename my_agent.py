"""
my_agent.py
Agent d'apprentissage par renforcement pour le jeu Corridor.

- QLearningAgent (tabulaire) avec réduction d'état
- MyAgent : wrapper "use_trained"
- Extension optionnelle : DQNAgent (approximation de valeur par réseau)

Ne modifie pas corridor.py (fichier du prof).
"""

from __future__ import annotations

import random
import pickle
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Any

import numpy as np

from corridor import Corridor, Action
from corridor_starter import BaseAgent


# =========================
#  Q-LEARNING TABULAIRE
# =========================

@dataclass
class PendingTransition:
    """Transition en attente (s, a, player_id) à mettre à jour plus tard."""
    state_key: str
    action: Action
    player_id: int


class QLearningAgent(BaseAgent):
    """
    Agent utilisant le Q-Learning tabulaire.

    Correction majeure (jeu à 2 joueurs):
    - On évite de faire max_a Q(s',a) sur les actions de l'adversaire.
    - On met à jour (s, a) seulement quand on revient à un état où c'est au tour
      du même agent (ou si la partie se termine).
    """

    def __init__(
        self,
        name: str = "QLearningAgent",
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.999,
        min_epsilon: float = 0.05,
        use_shortest_path: bool = True,
    ):
        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.use_shortest_path = use_shortest_path

        # Table Q : dict[state_key] -> dict[action_key] -> value
        self.q_table: Dict[str, Dict[str, float]] = {}

        # Pour la mise à jour correcte en jeu 2 joueurs
        self._pending: Optional[PendingTransition] = None

        # Statistiques
        self.training_stats = {
            "episodes": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "total_reward": 0.0,
            "game_lengths": [],
        }

    # ---------- Encodage état / action ----------

    def _state_to_key(self, obs: Dict) -> str:
        """
        Convertit un état en clé compacte.
        Réduction d'espace d'état: on garde l'essentiel.
        """
        p1 = obs["p1"]
        p2 = obs["p2"]
        to_play = obs["to_play"]

        # murs restants du joueur courant
        walls_left_current = obs["walls_left"][to_play]

        # distance (approx) à la ligne cible du joueur courant (plus rapide que shortest_path)
        target_row = obs["N"] - 1 if to_play == 1 else 0
        current_pos = p1 if to_play == 1 else p2
        distance = abs(current_pos[0] - target_row)

        # murs proches (rayon 2), limités (pour réduire l'espace)
        H = obs["H"]
        V = obs["V"]
        walls_nearby: List[str] = []
        N = obs["N"]

        r0, c0 = current_pos
        for r in range(max(0, r0 - 2), min(N, r0 + 3)):
            for c in range(max(0, c0 - 2), min(N, c0 + 3)):
                if (r, c) in H:
                    walls_nearby.append(f"H_{r}_{c}")
                if (r, c) in V:
                    walls_nearby.append(f"V_{r}_{c}")

        key = f"{to_play}_{p1}_{p2}_{walls_left_current}_{distance}"
        if walls_nearby:
            key += "_" + "_".join(sorted(walls_nearby)[:5])

        return key

    def _action_to_key(self, action: Action) -> str:
        return str(action)

    # ---------- Politique (ε-greedy) ----------

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        legal_actions = env.legal_actions()
        if not legal_actions:
            raise RuntimeError("Aucune action légale disponible.")

        state_key = self._state_to_key(obs)

        # Exploration
        if random.random() < self.epsilon:
            action = self._explore_action(legal_actions, env, obs)
        else:
            action = self._best_action_from_q(state_key, legal_actions, env, obs)

        # Mémoriser la transition pour update ultérieur (jeu 2 joueurs)
        self._pending = PendingTransition(state_key=state_key, action=action, player_id=obs["to_play"])
        return action

    def _best_action_from_q(
        self, state_key: str, legal_actions: List[Action], env: Corridor, obs: Dict
    ) -> Action:
        best_action = None
        best_value = -float("inf")

        state_actions = self.q_table.get(state_key, {})
        for action in legal_actions:
            ak = self._action_to_key(action)
            if ak in state_actions:
                v = state_actions[ak]
                if v > best_value:
                    best_value = v
                    best_action = action

        # inconnu -> heuristique
        if best_action is None:
            return self._heuristic_action(legal_actions, env, obs)

        return best_action

    def _explore_action(self, legal_actions: List[Action], env: Corridor, obs: Dict) -> Action:
        # 70% random, 30% heuristique
        if random.random() < 0.7:
            return random.choice(legal_actions)
        return self._heuristic_action(legal_actions, env, obs)

    def _heuristic_action(self, legal_actions: List[Action], env: Corridor, obs: Dict) -> Action:
        """
        Heuristique : tente de progresser; peut poser un mur si l'adversaire est plus proche.
        """
        current_player = obs["to_play"]
        opponent = 2 if current_player == 1 else 1

        move_actions = [a for a in legal_actions if a[0] == "M"]
        wall_actions = [a for a in legal_actions if a[0] == "W"]

        my_distance = env.shortest_path_length(current_player) or env.N * 2
        opp_distance = env.shortest_path_length(opponent) or env.N * 2

        # Si l'adversaire est plus proche, essayer un mur (avec probabilité)
        if (
            opp_distance < my_distance
            and wall_actions
            and obs["walls_left"][current_player] > 0
            and random.random() < 0.4
        ):
            best_wall = None
            best_increase = 0

            for action in wall_actions:
                env_clone = env.clone()
                env_clone.step(action)
                new_opp = env_clone.shortest_path_length(opponent) or env.N * 2
                inc = new_opp - opp_distance
                if inc > best_increase:
                    best_increase = inc
                    best_wall = action

            if best_wall is not None and best_increase > 0:
                return best_wall

        # Sinon, meilleur move (minimise ma distance)
        if move_actions:
            best_move = None
            best_new_dist = float("inf")

            for action in move_actions:
                env_clone = env.clone()
                env_clone.step(action)
                new_d = env_clone.shortest_path_length(current_player) or env.N * 2
                if new_d < best_new_dist:
                    best_new_dist = new_d
                    best_move = action

            if best_move is not None:
                return best_move

        return random.choice(legal_actions)

    # ---------- Update Q-learning (jeu 2 joueurs) ----------

    def maybe_update_after_step(
        self,
        prev_obs: Dict,
        action: Action,
        next_obs: Dict,
        done: bool,
        info: Dict[str, Any],
        agent_player_id: int,
        shaped_reward: float,
        env: Corridor,
    ) -> None:
        """
        À appeler après chaque env.step(action).

        Logique :
        - si le coup joué était celui de l'agent (agent_player_id), on stocke pending (déjà fait dans select_action)
        - on met à jour pending uniquement quand :
          (a) la partie se termine, ou
          (b) on revient au tour de l'agent (donc next_obs['to_play'] == agent_player_id)
        """
        if self._pending is None:
            return

        # On ne met à jour que la transition du joueur correspondant
        if self._pending.player_id != agent_player_id:
            return

        # Condition de mise à jour : fin de partie ou retour au tour de l'agent
        if (not done) and (next_obs["to_play"] != agent_player_id):
            return

        s = self._pending.state_key
        a = self._pending.action
        ak = self._action_to_key(a)

        # init
        if s not in self.q_table:
            self.q_table[s] = {}
        if ak not in self.q_table[s]:
            self.q_table[s][ak] = 0.0

        # état suivant "valide" pour l'agent (soit terminal, soit état où c'est à lui)
        s2 = self._state_to_key(next_obs)

        # next actions si non terminal
        max_next_q = 0.0
        if not done:
            legal = env.legal_actions()  # ici, c'est bien le tour de l'agent
            if legal:
                state_actions = self.q_table.get(s2, {})
                vals = []
                for ap in legal:
                    apk = self._action_to_key(ap)
                    vals.append(state_actions.get(apk, 0.0))
                max_next_q = max(vals) if vals else 0.0

        q = self.q_table[s][ak]
        target = shaped_reward + self.gamma * max_next_q
        self.q_table[s][ak] = q + self.alpha * (target - q)

        self._pending = None

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    # ---------- Save / Load ----------

    def save(self, filename: str = "q_agent.pkl") -> None:
        with open(filename, "wb") as f:
            pickle.dump(
                {
                    "q_table": self.q_table,
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                    "epsilon_decay": self.epsilon_decay,
                    "min_epsilon": self.min_epsilon,
                    "training_stats": self.training_stats,
                },
                f,
            )

    def load(self, filename: str = "q_agent.pkl") -> None:
        try:
            with open(filename, "rb") as f:
                data = pickle.load(f)
            self.q_table = data["q_table"]
            self.alpha = data.get("alpha", self.alpha)
            self.gamma = data.get("gamma", self.gamma)
            self.epsilon = data.get("epsilon", self.epsilon)
            self.epsilon_decay = data.get("epsilon_decay", self.epsilon_decay)
            self.min_epsilon = data.get("min_epsilon", self.min_epsilon)
            self.training_stats = data.get("training_stats", self.training_stats)
        except FileNotFoundError:
            print(f"Fichier {filename} non trouvé. Démarrage avec un agent vide.")


class MyAgent(QLearningAgent):
    """
    Agent principal utilisé par corridor_starter.py.

    - use_trained=True : charge q_table + epsilon=0 pour évaluation.
    - use_trained=False : heuristique + Q-table (si elle se remplit en cours de jeu).
    """

    def __init__(self, name: str = "MyAgent", use_trained: bool = False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.use_trained = use_trained

        if use_trained:
            try:
                self.load("my_agent_trained.pkl")
                # Important: pas d'exploration en évaluation
                self.epsilon = 0.0
                print(f"Agent {name} chargé : {len(self.q_table)} états (epsilon=0)")
            except Exception:
                print("Impossible de charger my_agent_trained.pkl. Mode heuristique.")
                self.epsilon = 0.0

    def get_stats(self) -> Dict[str, Any]:
        return {"q_table_size": len(self.q_table), "epsilon": self.epsilon, **self.training_stats}


# =========================
#  EXTENSION OPTIONNELLE: DQN
# =========================

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:
    torch = None
    nn = None
    optim = None


class DQNAgent(BaseAgent):
    """
    Extension optionnelle:
    Fonction de valeur approchée par réseau (DQN simplifié).
    - Évalue Q(s,a) pour chaque action légale et choisit l'action max.
    - Entraînement optionnel dans train.py (si torch est disponible).
    """

    def __init__(self, name: str = "DQNAgent"):
        super().__init__(name=name)
        if torch is None:
            raise ImportError("PyTorch n'est pas installé. DQNAgent indisponible.")
        self.model = nn.Sequential(
            nn.Linear(10, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()

    def _encode_sa(self, obs: Dict, action: Action) -> "torch.Tensor":
        """
        Encodage simple état-action (features compactes).
        """
        p1r, p1c = obs["p1"]
        p2r, p2c = obs["p2"]
        to_play = obs["to_play"]
        wl1 = obs["walls_left"][1]
        wl2 = obs["walls_left"][2]

        # action features
        if action[0] == "M":
            ar, ac = action[1]
            atype = 0
            aextra = 0
        else:
            # ("W", (r,c,ori)) ori = "H" / "V"
            ar, ac, ori = action[1]
            atype = 1
            aextra = 1 if ori == "H" else 2

        x = np.array([p1r, p1c, p2r, p2c, to_play, wl1, wl2, atype, ar, ac], dtype=np.float32)
        return torch.tensor(x)

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        actions = env.legal_actions()
        if not actions:
            raise RuntimeError("Aucune action légale disponible.")

        with torch.no_grad():
            best_a = None
            best_v = -1e18
            for a in actions:
                v = self.model(self._encode_sa(obs, a)).item()
                if v > best_v:
                    best_v = v
                    best_a = a
        return best_a if best_a is not None else random.choice(actions)
