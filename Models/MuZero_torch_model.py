import torch
import config
import collections
import numpy as np
import time
from typing import List, Dict, Tuple, Optional, Any


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# TFT-182: Embedding-based observation schema constants
# Embedding table sizes
NUM_CHAMPIONS = 58
CHAMPION_EMBED_DIM = 32
NUM_ITEMS = 37
ITEM_EMBED_DIM = 24
NUM_TRAITS = 20
TRAIT_EMBED_DIM = 8
NUM_ORIGINS = 10
ORIGIN_EMBED_DIM = 8
NUM_TRAIT_EMBEDDINGS = 27

# Per-slot feature dimensions (post-embedding)
# champion(32) + items(3*24=72) + traits(8) + origins(8) + star(1) + chosen(1) = 122
PER_SLOT_DIM = 122
BOARD_SLOTS = 28
BENCH_CHAMP_SLOTS = 9
BENCH_ITEM_SLOTS = 10
SHOP_CHAMP_SLOTS = 5
NUM_OPPONENTS = 7

# Observation field dimensions
BOARD_DIM = BOARD_SLOTS * PER_SLOT_DIM  # 28 * 122 = 3416
BENCH_CHAMP_DIM = BENCH_CHAMP_SLOTS * PER_SLOT_DIM  # 9 * 122 = 1098
BENCH_ITEM_DIM = BENCH_ITEM_SLOTS * ITEM_EMBED_DIM  # 10 * 24 = 240
SHOP_CHAMP_DIM = SHOP_CHAMP_SLOTS * CHAMPION_EMBED_DIM  # 5 * 32 = 160
SHOP_CHOSEN_DIM = 1
TEAM_TRAITS_DIM = NUM_TRAITS  # 20
TEAM_ORIGINS_DIM = NUM_ORIGINS  # 10
PLAYER_STATE_DIM = 7
OPPONENT_BOARDS_DIM = NUM_OPPONENTS * BOARD_DIM  # 7 * 3416 = 23912
OPPONENT_INFO_DIM = NUM_OPPONENTS * 4  # 7 * 4 = 28

# Total observation size (without action mask)
TOTAL_OBS_DIM = (BOARD_DIM + BENCH_CHAMP_DIM + BENCH_ITEM_DIM +
                 SHOP_CHAMP_DIM + SHOP_CHOSEN_DIM +
                 TEAM_TRAITS_DIM + TEAM_ORIGINS_DIM +
                 PLAYER_STATE_DIM + OPPONENT_BOARDS_DIM +
                 OPPONENT_INFO_DIM)  # 28892

# Action mask size (7 selectors + 37 sources + 37 destinations)
ACTION_MASK_DIM = sum(config.ACTION_DIM)

# Full observation size including action mask
TOTAL_WITH_MASK = TOTAL_OBS_DIM + ACTION_MASK_DIM

NetworkOutput = collections.namedtuple(
    'NetworkOutput',
    'value reward policy_logits hidden_state')

def dcord_to_2dcord(dcord):
        x = dcord % 7
        y = (dcord - x) // 7
        return x, y

def action_to_one_hot(action):
    """Ensure action is in canonical one-hot format (batch, 81) for dynamics network."""
    from Models.action_conversion import action_3d_to_policy
    arr = np.asarray(action, dtype=np.float32)
    if arr.shape[-1] == config.ACTION_CONCAT_SIZE:
        return arr.reshape(-1, config.ACTION_CONCAT_SIZE)
    return np.array([action_3d_to_policy(a) for a in np.atleast_2d(arr)], dtype=np.float32)

action_to_3d = action_to_one_hot  # Alias for backward compatibility

def dict_to_cpu(dictionary):
    cpu_dict = {}
    for key, value in dictionary.items():
        if isinstance(value, torch.Tensor):
            cpu_dict[key] = value.cpu()
        elif isinstance(value, dict):
            cpu_dict[key] = dict_to_cpu(value)
        else:
            cpu_dict[key] = value
    return cpu_dict


class AbstractNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        pass

    def initial_inference(self, observation):
        pass

    def recurrent_inference(self, encoded_state, action):
        pass

    def get_weights(self):
        return dict_to_cpu(self.state_dict())

    def set_weights(self, weights):
        self.load_state_dict(weights)
        self.eval()

    # Renaming as to not override built-in functions
    def tft_save_model(self, episode):
        import os
        if not os.path.exists("./Checkpoints"):
            os.makedirs("./Checkpoints")

        path = f'./Checkpoints/checkpoint_{episode}'
        torch.save(self.state_dict(), path)

    # Renaming as to not override built-in functions
    def tft_load_model(self, episode):
        import os
        path = f'./Checkpoints/checkpoint_{episode}'
        if os.path.isfile(path):
            self.load_state_dict(torch.load(path))
            self.eval()
            print("Loading model episode {}".format(episode))
        else:
            print("Initializing model with new weights.")


class MuZeroNetwork(AbstractNetwork):
    def __init__(self):
        super().__init__()
        self.full_support_size = config.ENCODER_NUM_STEPS

        if getattr(config, 'USE_TRANSFORMER_ENCODER', False):
            self.representation_network = EntityTransformerRepNetwork(
                d_model=getattr(config, 'TRANSFORMER_D_MODEL', 128),
                nhead=getattr(config, 'TRANSFORMER_NHEAD', 4),
                hidden=config.HIDDEN_STATE_SIZE
            ).to(_get_device())
        else:
            self.representation_network = RepNetwork(
                config.OBSERVATION_SIZE,
                [config.HIDDEN_STATE_SIZE] * 5,
                config.HIDDEN_STATE_SIZE,
                1
            ).to(_get_device())

        # self.action_encodings = mlp(config.ACTION_CONCAT_SIZE, [config.LAYER_HIDDEN_SIZE] * 0,
        #                             config.HIDDEN_STATE_SIZE)

        self.dynamics_network = DynNetwork(
            config.HIDDEN_STATE_SIZE + config.ACTION_ENCODING_SIZE,
            [config.LAYER_HIDDEN_SIZE] * 6,
            config.HIDDEN_STATE_SIZE,
            self.full_support_size
        ).to(_get_device())

        self.prediction_network = PredNetwork(
            config.HIDDEN_STATE_SIZE,
            [config.LAYER_HIDDEN_SIZE] * 6,
            1,
            self.full_support_size
        ).to(_get_device())

    def compile_model(self, mode: str = "reduce-overhead"):
        """Compile internal prediction and dynamics networks with torch.compile for kernel fusion."""
        if hasattr(torch, "compile") and torch.cuda.is_available():
            try:
                self.prediction_network = torch.compile(self.prediction_network, mode=mode)
                self.dynamics_network = torch.compile(self.dynamics_network, mode=mode)
            except Exception as e:
                pass
        return self

    def predict_spatial_assignment(self, hidden_state: torch.Tensor, active_slots: List[int], max_units: int, noise_temperature: float = 0.0) -> Dict[int, int]:
        """Query AlphaStar Case B learned spatial heatmap head for collision-free board assignment."""
        return self.prediction_network.predict_spatial_assignment(hidden_state, active_slots, max_units, noise_temperature=noise_temperature)

    def predict_item_assignment(self, hidden_state: torch.Tensor, active_item_slots: List[int], active_champ_slots: List[int], noise_temperature: float = 0.0) -> List[Tuple[int, int]]:
        """Query AlphaStar Case B learned item heatmap head for optimal item-to-champion assignment."""
        return self.prediction_network.predict_item_assignment(hidden_state, active_item_slots, active_champ_slots, noise_temperature=noise_temperature)

    def compute_heatmaps(self, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Query spatial and item heatmap logits with gradients for advantage policy gradient training."""
        return self.prediction_network.compute_heatmaps(hidden_state)

    def prediction(self, encoded_state):
        policy_logits, value = self.prediction_network(encoded_state)
        return policy_logits, value

    def representation(self, observation):
        encoded_state = self.representation_network(observation)
        # Scale encoded state between [0, 1] (See appendix paper Training)
        min_encoded_state = encoded_state.min(dim=1, keepdim=True)[0]
        max_encoded_state = encoded_state.max(dim=1, keepdim=True)[0]
        scale_encoded_state = max_encoded_state - min_encoded_state
        scale_encoded_state[scale_encoded_state < 1e-5] += 1e-5
        encoded_state_normalized = (
            encoded_state - min_encoded_state
        ) / scale_encoded_state
        return encoded_state_normalized

    def dynamics(self, hidden_state, action):
        device = next(self.parameters()).device
        if isinstance(hidden_state, np.ndarray):
            hidden_state = torch.from_numpy(hidden_state).float().to(device)
        else:
            hidden_state = hidden_state.to(device)

        # Canonical format: action is [batch, 3] discrete action [type, t1, t2]
        action_tensor = torch.as_tensor(action, device=device)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        elif action_tensor.ndim == 3:
            action_tensor = action_tensor.squeeze(1)

        if action_tensor.shape[-1] == 3:
            # Native PyTorch one-hot encoding with bound clamping: 7 + 37 + 37 = 81
            act_long = action_tensor.long()
            a_type_idx = torch.clamp(act_long[:, 0], 0, config.ACTION_DIM[0] - 1)
            a_t1_idx = torch.clamp(act_long[:, 1], 0, config.ACTION_DIM[1] - 1)
            a_t2_idx = torch.clamp(act_long[:, 2], 0, config.ACTION_DIM[2] - 1)
            a_type = torch.nn.functional.one_hot(a_type_idx, num_classes=config.ACTION_DIM[0]).float()
            a_t1 = torch.nn.functional.one_hot(a_t1_idx, num_classes=config.ACTION_DIM[1]).float()
            a_t2 = torch.nn.functional.one_hot(a_t2_idx, num_classes=config.ACTION_DIM[2]).float()
            action_one_hot = torch.cat([a_type, a_t1, a_t2], dim=-1)
        else:
            action_one_hot = action_tensor.float()

        next_hidden_state = self.dynamics_network(hidden_state, action_one_hot)

        # Synthesize zero reward (terminal-only environment; value head predicts expected final outcome)
        reward = torch.zeros(next_hidden_state.shape[0], 1, device=next_hidden_state.device)

        # Scale encoded state between [0, 1] (See paper appendix Training)
        min_next_hidden_state = next_hidden_state.min(dim=1, keepdim=True)[0]
        max_next_hidden_state = next_hidden_state.max(dim=1, keepdim=True)[0]
        scale_next_hidden_state = max_next_hidden_state - min_next_hidden_state
        scale_next_hidden_state[scale_next_hidden_state < 1e-5] += 1e-5
        next_hidden_state_normalized = (
            next_hidden_state - min_next_hidden_state
        ) / scale_next_hidden_state

        return next_hidden_state_normalized, reward

    def initial_inference(self, observation):
        device = next(self.parameters()).device
        if isinstance(observation, np.ndarray):
            observation_tensor = torch.from_numpy(observation).float().to(device)
        else:
            observation_tensor = observation.to(device)

        # Ensure observation_tensor size matches config.OBSERVATION_SIZE explicitly
        target_size = config.OBSERVATION_SIZE
        size = observation_tensor.shape[-1] if observation_tensor.ndim > 1 else observation_tensor.shape[0]
        if size != target_size:
            raise ValueError(f"Observation size {size} does not match config.OBSERVATION_SIZE {target_size}!")

        hidden_state = self.representation(observation_tensor)
        policy_logits, value_logits = self.prediction(hidden_state)

        reward = np.zeros(observation.shape[0])

        value = value_logits

        outputs = {
            "value": value,
            "reward": reward,
            "policy_logits": policy_logits,
            "hidden_state": hidden_state,
        }
        return outputs

    def recurrent_inference(self, hidden_state, action):
        next_hidden_state, reward_logits = self.dynamics(hidden_state, action)
        policy_logits, value_logits = self.prediction(next_hidden_state)

        # In evaluation mode (inference/MCTS), we detach to save memory and prevent graph leaks.
        if not self.training:
            return {
                "value": value_logits.detach(),
                "reward": reward_logits.detach(),
                "policy_logits": policy_logits.detach(),
                "hidden_state": next_hidden_state.detach()
            }

        return {
            "value": value_logits,
            "reward": reward_logits,
            "policy_logits": policy_logits,
            "hidden_state": next_hidden_state
        }

def mlp(input_size,
        layer_sizes,
        output_size,
        output_activation=torch.nn.Identity,
        activation=torch.nn.LeakyReLU):
    sizes = [input_size] + layer_sizes + [output_size]
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [torch.nn.Linear(sizes[i], sizes[i + 1]), act()]
    return torch.nn.Sequential(*layers).to(_get_device())


class SpatialHeatmapHead(torch.nn.Module):
    """AlphaStar Case B Learnable Spatial Minimap Heatmap Decoder.

    Computes a 2D scaled dot-product spatial placement heatmap over the 28 board hexes
    for each of the 37 available unit slots:
        Heatmap(u, h) = (Q_u(s)^T * K_h(s)) / sqrt(d)  in R^{37 x 28}
    """
    def __init__(self, hidden: int = 2048, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        self.hex_keys = torch.nn.Parameter(torch.randn(28, d_model) * 0.02)
        self.context_proj = torch.nn.Linear(hidden, d_model, bias=False)

        self.unit_queries = torch.nn.Parameter(torch.randn(37, d_model) * 0.02)
        self.unit_proj = torch.nn.Linear(hidden, d_model, bias=False)
        self.scale = 1.0 / (d_model ** 0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        ctx = self.context_proj(h).unsqueeze(1)    # [batch, 1, d_model]
        u_ctx = self.unit_proj(h).unsqueeze(1)    # [batch, 1, d_model]

        K = self.hex_keys.unsqueeze(0) + ctx       # [batch, 28, d_model]
        Q = self.unit_queries.unsqueeze(0) + u_ctx # [batch, 37, d_model]

        return torch.bmm(Q, K.transpose(1, 2)) * self.scale


class ItemHeatmapHead(torch.nn.Module):
    """AlphaStar Case B Learnable Item-to-Champion Heatmap Decoder.

    Computes a 2D scaled dot-product affinity matrix between the 10 item bench slots
    and the 37 champion slots (28 board + 9 bench):
        ItemHeatmap(i, c) = (Q_item(s)_i^T * K_champ(s)_c) / sqrt(d)  in R^{10 x 37}
    """
    def __init__(self, hidden: int = 2048, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        self.item_queries = torch.nn.Parameter(torch.randn(10, d_model) * 0.02)
        self.item_proj = torch.nn.Linear(hidden, d_model, bias=False)

        self.champ_keys = torch.nn.Parameter(torch.randn(37, d_model) * 0.02)
        self.champ_proj = torch.nn.Linear(hidden, d_model, bias=False)
        self.scale = 1.0 / (d_model ** 0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        i_ctx = self.item_proj(h).unsqueeze(1)    # [batch, 1, d_model]
        c_ctx = self.champ_proj(h).unsqueeze(1)   # [batch, 1, d_model]

        Q = self.item_queries.unsqueeze(0) + i_ctx # [batch, 10, d_model]
        K = self.champ_keys.unsqueeze(0) + c_ctx   # [batch, 37, d_model]

        return torch.bmm(Q, K.transpose(1, 2)) * self.scale


class PredNetwork(torch.nn.Module):
    def __init__(self, input_size, layer_sizes, output_size, encoding_size) -> torch.nn.Module:
        super().__init__()

        self.relu = torch.nn.LeakyReLU(inplace=False)
        self.sigmoid = torch.nn.Sigmoid()

        hidden = input_size
        layer_sizes = layer_sizes if layer_sizes else [hidden] * 6

        self.dense1 = torch.nn.Linear(hidden, layer_sizes[0])
        self.res_layers = torch.nn.ModuleList()
        self.res_lns = torch.nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.res_layers.append(torch.nn.Linear(layer_sizes[i], layer_sizes[i]))
            self.res_lns.append(torch.nn.LayerNorm(layer_sizes[i]))

        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(layer_sizes[-1], layer_sizes[-1]),
            self.relu,
            torch.nn.Linear(layer_sizes[-1], 1)
        )

        # Autoregressive action heads conditioned on action type context
        h_last = layer_sizes[-1]
        self.type_head = torch.nn.Sequential(
            torch.nn.Linear(h_last, h_last),
            self.relu,
            torch.nn.Linear(h_last, config.ACTION_DIM[0])  # 7 action types
        )
        self.type_proj = torch.nn.Linear(config.ACTION_DIM[0], 64, bias=False)

        self.target1_head = torch.nn.Sequential(
            torch.nn.Linear(h_last + 64, h_last),
            self.relu,
            torch.nn.Linear(h_last, config.ACTION_DIM[1])  # 37 targets
        )
        self.target2_head = torch.nn.Sequential(
            torch.nn.Linear(h_last + 64, h_last),
            self.relu,
            torch.nn.Linear(h_last, config.ACTION_DIM[2])  # 37 targets
        )

        # AlphaStar / OpenAI Five style Entity-Aware Spatial Coordinate Attention
        self.slot_embeddings = torch.nn.Parameter(torch.randn(config.ACTION_DIM[1], 64) * 0.02)
        self.target1_spatial = torch.nn.Linear(h_last + 64, 64, bias=False)
        self.target2_spatial = torch.nn.Linear(h_last + 64, 64, bias=False)

        # AlphaStar Case B Learnable Spatial Minimap Heatmap Head
        self.spatial_heatmap_head = SpatialHeatmapHead(h_last, d_model=64)

        # AlphaStar Case B Learnable Item-to-Champion Heatmap Head
        self.item_heatmap_head = ItemHeatmapHead(h_last, d_model=64)

    def compute_heatmaps(self, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D spatial [batch, 37, 28] and item [batch, 10, 37] heatmap logits with gradients."""
        device = next(self.parameters()).device
        if not isinstance(hidden_state, torch.Tensor):
            hidden_state = torch.tensor(hidden_state, dtype=torch.float32, device=device)
        else:
            hidden_state = hidden_state.to(device)
        if hidden_state.dim() == 1:
            hidden_state = hidden_state.unsqueeze(0)
        x = self.relu(self.dense1(hidden_state))
        for i in range(len(self.res_layers)):
            residual = x
            x = self.res_lns[i](self.res_layers[i](x))
            x = self.relu(x) + residual
        spatial_logits = self.spatial_heatmap_head(x)  # [batch, 37, 28]
        item_logits = self.item_heatmap_head(x)        # [batch, 10, 37]
        return spatial_logits, item_logits

    def predict_spatial_assignment(self, hidden_state: torch.Tensor, active_slots: List[int], max_units: int, noise_temperature: float = 0.0) -> Dict[int, int]:
        """AlphaStar Case B: Compute learned 2D heatmap scores with optional Gumbel exploration noise."""
        device = next(self.parameters()).device
        if not isinstance(hidden_state, torch.Tensor):
            hidden_state = torch.tensor(hidden_state, dtype=torch.float32, device=device)
        else:
            hidden_state = hidden_state.to(device)
        if hidden_state.dim() == 1:
            hidden_state = hidden_state.unsqueeze(0)
        with torch.no_grad():
            x = self.relu(self.dense1(hidden_state))
            for i in range(len(self.res_layers)):
                residual = x
                x = self.res_lns[i](self.res_layers[i](x))
                x = self.relu(x) + residual
            heatmaps = self.spatial_heatmap_head(x)  # [1, 37, 28]
            scores = heatmaps[0].cpu().numpy()

        if noise_temperature > 0.0:
            u = np.random.uniform(1e-6, 1.0 - 1e-6, size=scores.shape)
            gumbel = -np.log(-np.log(u))
            scores = scores + noise_temperature * gumbel

        unit_conf = [(u, float(np.max(scores[u]))) for u in active_slots if 0 <= u < 37]
        unit_conf.sort(key=lambda x: x[1], reverse=True)

        to_deploy = [u for u, _ in unit_conf[:max_units]]
        occupied = set()
        assignment = {}

        for u in to_deploy:
            sorted_hexes = np.argsort(-scores[u])
            for h in sorted_hexes:
                h_int = int(h)
                if h_int not in occupied:
                    occupied.add(h_int)
                    assignment[u] = h_int
                    break

        return assignment

    def predict_item_assignment(self, hidden_state: torch.Tensor, active_item_slots: List[int], active_champ_slots: List[int], noise_temperature: float = 0.0) -> List[Tuple[int, int]]:
        """AlphaStar Case B: Compute learned 2D item heatmap scores with optional Gumbel exploration noise."""
        device = next(self.parameters()).device
        if not isinstance(hidden_state, torch.Tensor):
            hidden_state = torch.tensor(hidden_state, dtype=torch.float32, device=device)
        else:
            hidden_state = hidden_state.to(device)
        if hidden_state.dim() == 1:
            hidden_state = hidden_state.unsqueeze(0)
        with torch.no_grad():
            x = self.relu(self.dense1(hidden_state))
            for i in range(len(self.res_layers)):
                residual = x
                x = self.res_lns[i](self.res_layers[i](x))
                x = self.relu(x) + residual
            heatmaps = self.item_heatmap_head(x)  # [1, 10, 37]
            scores = heatmaps[0].cpu().numpy()

        if noise_temperature > 0.0:
            u = np.random.uniform(1e-6, 1.0 - 1e-6, size=scores.shape)
            gumbel = -np.log(-np.log(u))
            scores = scores + noise_temperature * gumbel

        pairs = []
        for i_slot in active_item_slots:
            for c_slot in active_champ_slots:
                if 0 <= i_slot < 10 and 0 <= c_slot < 37:
                    pairs.append((i_slot, c_slot, float(scores[i_slot, c_slot])))

        pairs.sort(key=lambda p: p[2], reverse=True)

        equipped_items = set()
        champ_item_counts = collections.defaultdict(int)
        assignment = []

        for i_slot, c_slot, _ in pairs:
            if i_slot not in equipped_items and champ_item_counts[c_slot] < 3:
                equipped_items.add(i_slot)
                champ_item_counts[c_slot] += 1
                assignment.append((int(i_slot), int(c_slot)))

        return assignment

    def forward(self, x):
        x = self.relu(self.dense1(x))
        for i in range(len(self.res_layers)):
            residual = x
            x = self.res_lns[i](self.res_layers[i](x))
            x = self.relu(x) + residual

        value = torch.sigmoid(self.value_head(x))

        # 1. Action type prediction
        type_logits = self.type_head(x)

        # 2. Differentiable action type context projection
        type_probs = torch.softmax(type_logits, dim=-1)
        type_ctx = self.type_proj(type_probs)

        # 3. Type-conditioned argument predictions with entity-aware spatial attention
        cond_x = torch.cat([x, type_ctx], dim=-1)
        q1 = self.target1_spatial(cond_x)
        q2 = self.target2_spatial(cond_x)
        spatial1 = torch.matmul(q1, self.slot_embeddings.t()) * 0.125
        spatial2 = torch.matmul(q2, self.slot_embeddings.t()) * 0.125

        t1_logits = self.target1_head(cond_x) + spatial1
        t2_logits = self.target2_head(cond_x) + spatial2

        policy = torch.cat([type_logits, t1_logits, t2_logits], dim=-1)
        return policy, value

    def __call__(self, x):
        return self.forward(x)


class RepNetwork(torch.nn.Module):
    """Representation network with learnable embeddings for TFT-182.

    Applies embedding lookups for champions, items, traits, and origins,
    then concatenates embedded features with scalar features before
    feeding into the residual MLP.
    """
    def __init__(self, input_size, layer_sizes, output_size, encoding_size) -> torch.nn.Module:
        super().__init__()
        hidden = output_size

        self.relu = torch.nn.LeakyReLU(inplace=False)

        # TFT-182: Learnable embedding tables
        # Champion embeddings: 58 champions -> 32-dim
        self.champion_embedding = torch.nn.Embedding(NUM_CHAMPIONS, CHAMPION_EMBED_DIM)

        # Item embeddings: 37 items -> 24-dim
        self.item_embedding = torch.nn.Embedding(NUM_ITEMS, ITEM_EMBED_DIM)

        # Trait embeddings: 27 traits (all 26 Set 4 traits + None) -> 8-dim
        self.trait_embedding = torch.nn.Embedding(NUM_TRAIT_EMBEDDINGS, TRAIT_EMBED_DIM)

        # Origin embeddings: 27 traits -> 8-dim
        self.origin_embedding = torch.nn.Embedding(NUM_TRAIT_EMBEDDINGS, ORIGIN_EMBED_DIM)

        # Initialize embeddings with small random values
        torch.nn.init.xavier_uniform_(self.champion_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_embedding.weight)
        torch.nn.init.xavier_uniform_(self.trait_embedding.weight)
        torch.nn.init.xavier_uniform_(self.origin_embedding.weight)

        # Compute total embedded feature dimension
        # Board: 28 slots * (champ(32) + 3*item(24) + traits(8) + origins(8) + star(1) + chosen(1))
        # = 28 * 122 = 3416
        # Bench champions: 9 * 122 = 1098
        # Bench items: 10 * 24 = 240
        # Shop champions: 5 * 32 = 160
        # Shop chosen: 1
        # Team traits: 20
        # Team origins: 10
        # Player state: 7
        # Opponent boards: 7 opponent boards mean-pooled (Deep Sets) -> 28 * 122 = 3416
        # Opponent info: 7 opponent infos mean-pooled (Deep Sets) -> 4
        # Total embedded dim for MLP input (reduced from 28892 -> 8372 floats)
        self.pooled_opp_boards_dim = BOARD_DIM
        self.pooled_opp_info_dim = 4
        self.embedded_dim = (BOARD_DIM + BENCH_CHAMP_DIM + BENCH_ITEM_DIM +
                             SHOP_CHAMP_DIM + SHOP_CHOSEN_DIM +
                             TEAM_TRAITS_DIM + TEAM_ORIGINS_DIM +
                             PLAYER_STATE_DIM + self.pooled_opp_boards_dim +
                             self.pooled_opp_info_dim)

        # First linear layer from embedded features to hidden state
        self.dense1 = torch.nn.Linear(self.embedded_dim, hidden)
        layer_sizes = layer_sizes if layer_sizes else [hidden] * 5
        self.res_layers = torch.nn.ModuleList()
        self.res_lns = torch.nn.ModuleList()
        for i, size in enumerate(layer_sizes):
            self.res_layers.append(torch.nn.Linear(hidden, size))
            self.res_lns.append(torch.nn.LayerNorm(size))

    def _extract_champion_id(self, slot_vector: torch.Tensor) -> torch.Tensor:
        """Extract champion ID from slot vector for a batch."""
        return torch.clamp(torch.round(slot_vector[:, 0]).long(), 0, NUM_CHAMPIONS - 1)

    def _extract_item_id(self, slot_vector: torch.Tensor, slot_idx: int) -> torch.Tensor:
        """Extract item ID from slot vector for a batch."""
        # item 0 at index 32, item 1 at 56, item 2 at 80
        item_val = slot_vector[:, 32 + (slot_idx * 24)]
        return torch.clamp(torch.round(item_val).long(), 0, NUM_ITEMS - 1)

    def _extract_trait_id(self, slot_vector: torch.Tensor, trait_idx: int) -> torch.Tensor:
        """Extract trait ID from slot vector for a batch."""
        if trait_idx == 0:
            val = slot_vector[:, 104]
        else:
            val = torch.zeros_like(slot_vector[:, 104])
        return torch.clamp(torch.round(val).long(), 0, NUM_TRAIT_EMBEDDINGS - 1)

    def _extract_origin_id(self, slot_vector: torch.Tensor, origin_idx: int) -> torch.Tensor:
        """Extract origin ID from slot vector for a batch."""
        if origin_idx == 0:
            val = slot_vector[:, 112]
        else:
            val = torch.zeros_like(slot_vector[:, 112])
        return torch.clamp(torch.round(val).long(), 0, NUM_TRAIT_EMBEDDINGS - 1)

    def _encode_slot(self, slot_vector: torch.Tensor) -> torch.Tensor:
        """Apply embedding lookups for a single board/bench slot across a batch."""
        # Mask of active slots: shape (batch, 1)
        active_mask = (slot_vector.abs().sum(dim=1, keepdim=True) >= 1e-6).float()

        # Get champion ID and apply embedding
        champ_id = self._extract_champion_id(slot_vector)
        champ_embed = self.champion_embedding(champ_id) * active_mask  # (batch, 32)

        # Get item IDs and apply embeddings
        item_embeds = []
        for i in range(3):
            item_id = self._extract_item_id(slot_vector, i)
            item_embeds.append(self.item_embedding(item_id))  # each (batch, 24)
        three_items = torch.cat(item_embeds, dim=1) * active_mask  # (batch, 72)

        # Get trait IDs and apply embeddings
        trait_embeds = []
        for i in range(2):
            trait_id = self._extract_trait_id(slot_vector, i)
            trait_embeds.append(self.trait_embedding(trait_id))  # each (batch, 8)
        traits_embed = (trait_embeds[0] + trait_embeds[1]) * active_mask  # (batch, 8)

        # Get origin IDs and apply embeddings
        origin_embeds = []
        for i in range(2):
            origin_id = self._extract_origin_id(slot_vector, i)
            origin_embeds.append(self.origin_embedding(origin_id))  # each (batch, 8)
        origins_embed = (origin_embeds[0] + origin_embeds[1]) * active_mask  # (batch, 8)

        # Concatenate: champ(32) + items(72) + traits(8) + origins(8) + star(1) + chosen(1) = 122
        star_level = slot_vector[:, 120:121] * active_mask
        chosen_flag = slot_vector[:, 121:122] * active_mask
        slot_embed = torch.cat([champ_embed, three_items, traits_embed,
                                origins_embed, star_level, chosen_flag], dim=1)
        return slot_embed

    def forward(self, x):
        # Flatten input to [batch, total_obs_dim]
        x = torch.flatten(x, start_dim=1)
        device = x.device

        # TFT-182: Apply embedding lookups and build embedded representation
        offset = 0

        # 1. Board: vectorized across all slots
        board_slice = x[:, offset:offset + BOARD_DIM].contiguous()
        board_shape = board_slice.view(-1, BOARD_SLOTS, PER_SLOT_DIM)
        offset += BOARD_DIM
        board_flat = board_shape.reshape(-1, PER_SLOT_DIM)
        board_embed = self._encode_slot(board_flat)
        board_repr = board_embed.view(-1, BOARD_SLOTS * 122)

        # 2. Bench champions: vectorized across all slots
        bench_champ_slice = x[:, offset:offset + BENCH_CHAMP_DIM].contiguous()
        bench_champ_shape = bench_champ_slice.view(-1, BENCH_CHAMP_SLOTS, PER_SLOT_DIM)
        offset += BENCH_CHAMP_DIM
        bench_champ_flat = bench_champ_shape.reshape(-1, PER_SLOT_DIM)
        bench_champ_embed = self._encode_slot(bench_champ_flat)
        bench_champ_repr = bench_champ_embed.view(-1, BENCH_CHAMP_SLOTS * 122)

        # 3. Bench items: vectorized across all slots
        bench_item_slice = x[:, offset:offset + BENCH_ITEM_DIM].contiguous()
        bench_item_shape = bench_item_slice.view(-1, BENCH_ITEM_SLOTS, ITEM_EMBED_DIM)
        offset += BENCH_ITEM_DIM
        bench_item_flat = bench_item_shape.reshape(-1, ITEM_EMBED_DIM)
        active_mask = (bench_item_flat.abs().sum(dim=1, keepdim=True) >= 1e-6).float()
        item_id = torch.clamp(torch.round(bench_item_flat[:, 0]).long(), 0, NUM_ITEMS - 1)
        item_embed = self.item_embedding(item_id) * active_mask
        bench_items_repr = item_embed.view(-1, BENCH_ITEM_SLOTS * ITEM_EMBED_DIM)

        # 4. Shop champions: vectorized across all slots
        shop_slice = x[:, offset:offset + SHOP_CHAMP_DIM].contiguous()
        shop_shape = shop_slice.view(-1, SHOP_CHAMP_SLOTS, CHAMPION_EMBED_DIM)
        offset += SHOP_CHAMP_DIM
        shop_flat = shop_shape.reshape(-1, CHAMPION_EMBED_DIM)
        active_mask = (shop_flat.abs().sum(dim=1, keepdim=True) >= 1e-6).float()
        champ_id = torch.clamp(torch.round(shop_flat[:, 0]).long(), 0, NUM_CHAMPIONS - 1)
        champ_embed = self.champion_embedding(champ_id) * active_mask
        shop_champs_repr = champ_embed.view(-1, SHOP_CHAMP_SLOTS * CHAMPION_EMBED_DIM)

        # 5. Shop chosen: scalar
        shop_chosen = x[:, offset:offset + SHOP_CHOSEN_DIM]
        offset += SHOP_CHOSEN_DIM

        # 6. Team traits: (batch, 20) - normalized floats
        team_traits = x[:, offset:offset + TEAM_TRAITS_DIM]
        offset += TEAM_TRAITS_DIM

        # 7. Team origins: (batch, 10) - normalized floats
        team_origins = x[:, offset:offset + TEAM_ORIGINS_DIM]
        offset += TEAM_ORIGINS_DIM

        # 8. Player state: (batch, 7) - scalars
        player_state = x[:, offset:offset + PLAYER_STATE_DIM]
        offset += PLAYER_STATE_DIM

        # 9. Opponent boards: vectorized across opponents and slots, then mean-pooled (Deep Sets)
        opp_boards_slice = x[:, offset:offset + OPPONENT_BOARDS_DIM].contiguous()
        opp_boards_shape = opp_boards_slice.view(-1, NUM_OPPONENTS, BOARD_SLOTS, PER_SLOT_DIM)
        offset += OPPONENT_BOARDS_DIM
        opp_flat = opp_boards_shape.reshape(-1, PER_SLOT_DIM)
        opp_embed = self._encode_slot(opp_flat)
        opp_boards_repr = opp_embed.view(-1, NUM_OPPONENTS, BOARD_SLOTS * 122)
        opp_boards_pooled = opp_boards_repr.mean(dim=1)  # (batch, BOARD_SLOTS * 122 = 3416)

        # 10. Opponent info: (batch, 7, 4) - mean-pooled across opponents
        opp_info = x[:, offset:offset + OPPONENT_INFO_DIM]
        offset += OPPONENT_INFO_DIM
        opp_info_pooled = opp_info.view(-1, NUM_OPPONENTS, 4).mean(dim=1)  # (batch, 4)

        # Concatenate all embedded features
        embedded = torch.cat([
            board_repr,
            bench_champ_repr,
            bench_items_repr,
            shop_champs_repr,
            shop_chosen,
            team_traits,
            team_origins,
            player_state,
            opp_boards_pooled,
            opp_info_pooled
        ], dim=1)  # (batch, embedded_dim)

        # Feed through residual MLP
        x = self.relu(self.dense1(embedded))
        for i in range(len(self.res_layers)):
            residual = x
            x = self.res_lns[i](self.res_layers[i](x))
            x = self.relu(x) + residual

        return x

    def __call__(self, x):
        return self.forward(x)


class EntityTransformerRepNetwork(torch.nn.Module):
    """SOTA Entity Transformer & Cross-Attention Opponent Encoder (AlphaStar / OpenAI Five).

    Replaces the 59M-parameter flat dense bottleneck with:
    1. Multi-head self-attention over own board and bench units (37 slots).
    2. Shared-weight permutation-invariant encoding of 7 opponent boards (28 slots each).
    3. Multi-head cross-attention where own units attend to opponent threat summaries.
    4. Projection to canonical MuZero hidden state (d = 2048).
    """
    def __init__(self, d_model: int = 128, nhead: int = 4, hidden: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.hidden = hidden
        self.relu = torch.nn.LeakyReLU(inplace=False)

        # 1. Embedding tables
        self.champion_embedding = torch.nn.Embedding(NUM_CHAMPIONS, CHAMPION_EMBED_DIM)
        self.item_embedding = torch.nn.Embedding(NUM_ITEMS, ITEM_EMBED_DIM)
        self.trait_embedding = torch.nn.Embedding(NUM_TRAIT_EMBEDDINGS, TRAIT_EMBED_DIM)
        self.origin_embedding = torch.nn.Embedding(NUM_TRAIT_EMBEDDINGS, ORIGIN_EMBED_DIM)

        torch.nn.init.xavier_uniform_(self.champion_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_embedding.weight)
        torch.nn.init.xavier_uniform_(self.trait_embedding.weight)
        torch.nn.init.xavier_uniform_(self.origin_embedding.weight)

        # 2. Slot feature projection & spatial coordinate embeddings
        self.slot_proj = torch.nn.Linear(PER_SLOT_DIM, d_model)
        self.own_pos_emb = torch.nn.Parameter(torch.randn(37, d_model) * 0.02)
        self.opp_pos_emb = torch.nn.Parameter(torch.randn(28, d_model) * 0.02)

        # 3. Self-Attention over own 37 units (28 board + 9 bench)
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            batch_first=True, norm_first=True
        )
        self.own_transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)

        # 4. Opponent info & cross-attention
        self.opp_info_proj = torch.nn.Linear(OPPONENT_INFO_DIM // NUM_OPPONENTS, d_model)
        self.cross_attention = torch.nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.cross_norm = torch.nn.LayerNorm(d_model)

        # 5. Global context projections
        self.bench_item_proj = torch.nn.Linear(ITEM_EMBED_DIM, d_model)
        self.shop_proj = torch.nn.Linear(CHAMPION_EMBED_DIM, d_model)
        self.player_state_proj = torch.nn.Linear(PLAYER_STATE_DIM, d_model)
        self.synergies_proj = torch.nn.Linear(TEAM_TRAITS_DIM + TEAM_ORIGINS_DIM, d_model)

        # 6. Fused output projection to MuZero hidden state (2048)
        self.fused_proj = torch.nn.Linear(7 * d_model, hidden)
        self.res_layers = torch.nn.ModuleList([torch.nn.Linear(hidden, hidden) for _ in range(3)])
        self.res_lns = torch.nn.ModuleList([torch.nn.LayerNorm(hidden) for _ in range(3)])

    def _extract_champion_id(self, slot_vector: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.round(slot_vector[:, 0]).long(), 0, NUM_CHAMPIONS - 1)

    def _extract_item_id(self, slot_vector: torch.Tensor, slot_idx: int) -> torch.Tensor:
        item_val = slot_vector[:, 32 + (slot_idx * 24)]
        return torch.clamp(torch.round(item_val).long(), 0, NUM_ITEMS - 1)

    def _extract_trait_id(self, slot_vector: torch.Tensor, trait_idx: int) -> torch.Tensor:
        val = slot_vector[:, 104] if trait_idx == 0 else torch.zeros_like(slot_vector[:, 104])
        return torch.clamp(torch.round(val).long(), 0, NUM_TRAIT_EMBEDDINGS - 1)

    def _extract_origin_id(self, slot_vector: torch.Tensor, origin_idx: int) -> torch.Tensor:
        val = slot_vector[:, 112] if origin_idx == 0 else torch.zeros_like(slot_vector[:, 112])
        return torch.clamp(torch.round(val).long(), 0, NUM_TRAIT_EMBEDDINGS - 1)

    def _encode_slot(self, slot_vector: torch.Tensor) -> torch.Tensor:
        active_mask = (slot_vector.abs().sum(dim=1, keepdim=True) >= 1e-6).float()
        champ_id = self._extract_champion_id(slot_vector)
        champ_embed = self.champion_embedding(champ_id) * active_mask

        item_embeds = [self.item_embedding(self._extract_item_id(slot_vector, i)) for i in range(3)]
        three_items = torch.cat(item_embeds, dim=1) * active_mask

        traits_embed = (self.trait_embedding(self._extract_trait_id(slot_vector, 0)) +
                        self.trait_embedding(self._extract_trait_id(slot_vector, 1))) * active_mask

        origins_embed = (self.origin_embedding(self._extract_origin_id(slot_vector, 0)) +
                         self.origin_embedding(self._extract_origin_id(slot_vector, 1))) * active_mask

        star_level = slot_vector[:, 120:121] * active_mask
        chosen_flag = slot_vector[:, 121:122] * active_mask
        return torch.cat([champ_embed, three_items, traits_embed, origins_embed, star_level, chosen_flag], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        batch = x.size(0)
        offset = 0

        # 1. Own Board (28) & Bench (9) -> 37 slots
        board_raw = x[:, offset:offset + BOARD_DIM].reshape(-1, PER_SLOT_DIM)
        offset += BOARD_DIM
        bench_champ_raw = x[:, offset:offset + BENCH_CHAMP_DIM].reshape(-1, PER_SLOT_DIM)
        offset += BENCH_CHAMP_DIM

        own_raw = torch.cat([board_raw, bench_champ_raw], dim=0)
        own_encoded = self._encode_slot(own_raw).view(batch, 37, PER_SLOT_DIM)
        own_tokens = self.slot_proj(own_encoded) + self.own_pos_emb
        own_tokens = self.own_transformer(own_tokens)  # [batch, 37, d_model]

        # 2. Bench items (10 slots)
        bench_items_raw = x[:, offset:offset + BENCH_ITEM_DIM].view(batch, BENCH_ITEM_SLOTS, ITEM_EMBED_DIM)
        offset += BENCH_ITEM_DIM
        items_pooled = self.bench_item_proj(bench_items_raw).mean(dim=1)  # [batch, d_model]

        # 3. Shop champions (5 slots)
        shop_raw = x[:, offset:offset + SHOP_CHAMP_DIM].view(batch, SHOP_CHAMP_SLOTS, CHAMPION_EMBED_DIM)
        offset += SHOP_CHAMP_DIM
        shop_pooled = self.shop_proj(shop_raw).mean(dim=1)  # [batch, d_model]

        # 4. Shop chosen (1)
        shop_chosen = x[:, offset:offset + SHOP_CHOSEN_DIM]
        offset += SHOP_CHOSEN_DIM

        # 5. Team traits (20) & Origins (10)
        synergies_raw = x[:, offset:offset + TEAM_TRAITS_DIM + TEAM_ORIGINS_DIM]
        offset += TEAM_TRAITS_DIM + TEAM_ORIGINS_DIM
        syn_token = self.synergies_proj(synergies_raw)  # [batch, d_model]

        # 6. Player state (7)
        player_state = x[:, offset:offset + PLAYER_STATE_DIM]
        offset += PLAYER_STATE_DIM
        player_token = self.player_state_proj(player_state)  # [batch, d_model]

        # 7. Opponent Boards (7 opponents x 28 slots = 196 slots) - SHARED WEIGHTS
        opp_boards_raw = x[:, offset:offset + OPPONENT_BOARDS_DIM].reshape(-1, PER_SLOT_DIM)
        offset += OPPONENT_BOARDS_DIM
        opp_encoded = self._encode_slot(opp_boards_raw).view(batch * NUM_OPPONENTS, BOARD_SLOTS, PER_SLOT_DIM)
        opp_tokens = self.slot_proj(opp_encoded) + self.opp_pos_emb  # [batch * 7, 28, d_model]
        opp_board_summary = opp_tokens.mean(dim=1).view(batch, NUM_OPPONENTS, self.d_model)  # [batch, 7, d_model]

        # 8. Opponent Info (7 x 4)
        opp_info_raw = x[:, offset:offset + OPPONENT_INFO_DIM].view(batch, NUM_OPPONENTS, -1)
        offset += OPPONENT_INFO_DIM
        opp_summary_tokens = opp_board_summary + self.opp_info_proj(opp_info_raw)  # [batch, 7, d_model]

        # 9. Cross-Attention: Own units query opponent summaries
        cross_out, _ = self.cross_attention(query=own_tokens, key=opp_summary_tokens, value=opp_summary_tokens)
        own_tokens = self.cross_norm(own_tokens + cross_out)  # [batch, 37, d_model]

        # 10. Pooling & Projection to MuZero Hidden State (2048)
        own_mean = own_tokens.mean(dim=1)
        own_max = own_tokens.max(dim=1).values
        opp_mean = opp_summary_tokens.mean(dim=1)

        fused = torch.cat([own_mean, own_max, opp_mean, items_pooled, shop_pooled, syn_token, player_token], dim=-1)
        h = self.relu(self.fused_proj(fused))
        for l, ln in zip(self.res_layers, self.res_lns):
            h = self.relu(ln(l(h))) + h

        return h

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class DynNetwork(torch.nn.Module):
    def __init__(self, input_size, layer_sizes, output_size, encoding_size) -> torch.nn.Module:
        super().__init__()
        self.relu = torch.nn.LeakyReLU(inplace=False)
        layer_sizes = layer_sizes if layer_sizes else [input_size] * 6
        layer_sizes = list(layer_sizes)
        hidden = config.HIDDEN_STATE_SIZE
        if len(layer_sizes) > 0:
            layer_sizes = [hidden] * len(layer_sizes)
        self.dense1 = torch.nn.Linear(input_size, hidden)
        for i, size in enumerate(layer_sizes):
            prev_size = layer_sizes[i - 1] if i > 0 else layer_sizes[0]
            setattr(self, f'dense{i + 2}', torch.nn.Linear(prev_size, size))
        self.layer_sizes = layer_sizes

    def forward(self, x, action):
        if action.dim() == 3:
            action = action.squeeze(1)
        x = torch.cat((x, action), dim=1)
        x = self.relu(self.dense1(x))
        for i in range(len(self.layer_sizes)):
            layer = getattr(self, f'dense{i + 2}')
            residual = x
            x = self.relu(layer(x))
            x = x + residual
        return x

    def __call__(self, x, action):
        return self.forward(x, action)

def resnet(input_size,
        layer_sizes,
        output_size):
    sizes = [input_size] + layer_sizes + [output_size]
    layers = []
    for i in range(0, len(sizes) - 1):
        layers += [ResLayer(sizes[i], sizes[i + 1])]

    return torch.nn.Sequential(*layers).to(_get_device())

class MultiMlp(torch.nn.Module):
    def __init__(self,
                 input_size,
                 layer_sizes,
                 output_sizes,
                 output_activation=torch.nn.Identity,
                 activation=torch.nn.LeakyReLU):
        super().__init__()

        sizes = [input_size] + layer_sizes
        layers = []
        for i in range(len(sizes) - 1):
            act = activation
            layers += [torch.nn.Linear(sizes[i], sizes[i + 1]), act()]
        self.encoding_layer = torch.nn.Sequential(*layers).to(_get_device())

        self.head_0 = torch.nn.Sequential(
                torch.nn.Linear(layer_sizes[-1], output_sizes[0])
            ).to(_get_device())

    def forward(self, x):
        x = self.encoding_layer(x)
        output = []
        output.append(self.head_0(x))
        return output

    def __call__(self, x):
        return self.forward(x)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> torch.nn.Conv2d:
    """1x1 convolution"""
    return torch.nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class ResLayer(torch.nn.Module):
    def __init__(self, input_channels, n_kernels) -> torch.nn.Module:
        super().__init__()

        self.conv1 = torch.nn.Conv1d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm1d(256)
        self.conv2 = torch.nn.Conv1d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = torch.nn.BatchNorm1d(256)
        self.relu = torch.nn.LeakyReLU(inplace=False)

    def forward(self, x):
        input = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += input

        return self.relu(out)

    def __call__(self, x):
        return self.forward(x)

class ValueEncoder:
    """Encoder for reward and value targets from Appendix of MuZero Paper."""

    def __init__(self,
                 min_value,
                 max_value,
                 num_steps,
                 use_contractive_mapping=True):
        if not max_value > min_value:
            raise ValueError('max_value must be > min_value')
        min_value = float(min_value)
        max_value = float(max_value)
        if use_contractive_mapping:
            max_value = contractive_mapping(max_value)
            min_value = contractive_mapping(min_value)
        if num_steps <= 0:
            num_steps = np.ceil(max_value) + 1 - np.floor(min_value)
        self.min_value = min_value
        self.max_value = max_value
        self.value_range = max_value - min_value
        self.num_steps = num_steps
        self.step_size = self.value_range / (num_steps - 1)
        self.step_range_int = np.arange(0, self.num_steps, dtype=int)
        self.step_range_float = self.step_range_int.astype(float)
        self.use_contractive_mapping = use_contractive_mapping

    def encode(self, value):  # not worth optimizing
        if len(value.shape) != 1:
            raise ValueError(
                'Expected value to be 1D Tensor [batch_size], but got {}.'.format(
                    value.shape))
        if self.use_contractive_mapping:
            value = contractive_mapping(value)
        value = np.expand_dims(value, -1)
        clipped_value = np.clip(value, self.min_value, self.max_value)
        above_min = clipped_value - self.min_value
        num_steps = above_min / self.step_size
        lower_step = np.floor(num_steps)
        upper_mod = num_steps - lower_step
        lower_step = lower_step.astype(int)
        upper_step = lower_step + 1
        lower_mod = 1.0 - upper_mod
        lower_encoding, upper_encoding = (
            np.equal(step, self.step_range_int).astype(float) * mod
            for step, mod in (
                (lower_step, lower_mod),
                (upper_step, upper_mod),)
        )
        return lower_encoding + upper_encoding

    def decode(self, logits):  # not worth optimizing
        if len(logits.shape) != 2:
            raise ValueError('Expected logits to be 2D Tensor [batch_size, steps], but got {}.'
                .format(logits.shape))
        num_steps = np.sum(logits * self.step_range_float, -1)
        above_min = num_steps * self.step_size
        value = above_min + self.min_value
        if self.use_contractive_mapping:
            value = inverse_contractive_mapping(value)
        return value


# From the MuZero paper.
def contractive_mapping(x, eps=0.001):
    return np.sign(x) * (np.sqrt(np.abs(x) + 1.) - 1.) + eps * x


# From the MuZero paper.
def inverse_contractive_mapping(x, eps=0.001):
    return np.sign(x) * \
           (np.square((np.sqrt(4 * eps * (np.abs(x) + 1. + eps) + 1.) - 1.) / (2. * eps)) - 1.)

# Softmax function in np because we're converting it anyway
def softmax_stable(x):
    return np.exp(x - np.max(x)) / np.exp(x - np.max(x)).sum()
