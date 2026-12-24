import config
import collections
import random
import torch
import numpy as np


Prediction = collections.namedtuple(
    'Prediction',
    'value reward policy_logits hidden_state')


class Trainer(object):
    def __init__(self):
        self.optimizer = None
        self.scheduler = None

    def create_optimizer(self, agent):
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.INIT_LEARNING_RATE)
        return optimizer

    def create_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.LEARNING_RATE_DECAY,
            eta_min=config.INIT_LEARNING_RATE * config.LR_DECAY_FUNCTION
        )

    def train_network(self, batch, combats, agent, train_step, summary_writer):
        if self.optimizer is None:
            self.optimizer = self.create_optimizer(agent)
            self.scheduler = self.create_scheduler(self.optimizer)
        observation, action, value, reward, policy, target_obs, bootstrap_depth = batch
        agent.train()

        self.optimizer.zero_grad(set_to_none=True)

        device_type = 'cuda' if next(agent.parameters()).is_cuda else 'cpu'
        use_amp = getattr(config, 'USE_AMP', True) and (device_type == 'cuda' and torch.cuda.is_bf16_supported())

        if use_amp:
            with torch.amp.autocast(device_type, dtype=torch.bfloat16):
                loss = self.compute_loss(agent, observation, action, value, reward, policy, target_obs, bootstrap_depth, combats, train_step, summary_writer)
                loss = loss.mean()
        else:
            loss = self.compute_loss(agent, observation, action, value, reward, policy, target_obs, bootstrap_depth, combats, train_step, summary_writer)
            loss = loss.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=config.MAX_GRAD_NORM)

        self.optimizer.step()
        self.scheduler.step()

        return loss.detach()

    def compute_loss(self, agent, observation, action, target_value, target_reward, target_policy, target_obs, bootstrap_depth, combats, train_step, summary_writer):

        device = next(agent.parameters()).device
        target_value = torch.as_tensor(target_value, dtype=torch.float32, device=device)
        bootstrap_depth = torch.as_tensor(bootstrap_depth, dtype=torch.float32, device=device)
        if not isinstance(observation, torch.Tensor):
            observation = torch.as_tensor(observation, dtype=torch.float32, device=device)
        else:
            observation = observation.to(device)

        if not isinstance(action, torch.Tensor):
            action = torch.as_tensor(action, dtype=torch.float32, device=device)
        else:
            action = action.to(device)

        # initial step
        output = agent.initial_inference(observation)

        predictions = [
            Prediction(
                value=output["value"],
                reward=output["reward"],
                policy_logits=output["policy_logits"],
                hidden_state=output["hidden_state"],
            )
        ]

        # recurrent steps
        num_recurrent_steps = config.UNROLL_STEPS-1
        for rstep in range(num_recurrent_steps):
            # 1.0 and 0.5 because we scale prior to the recurrent inference. 0.5 if scaled afterwards.
            hidden_state_gradient_scale = 1.0 if rstep == 0 else 0.5
            hidden_state = output["hidden_state"]
            hidden_state.requires_grad_(True).register_hook(lambda grad: grad * hidden_state_gradient_scale)
            output = agent.recurrent_inference(
                hidden_state,
                action[:, rstep],
            )
            predictions.append(
                Prediction(
                    value=output["value"],
                    reward=output["reward"],
                    policy_logits=output["policy_logits"],
                    hidden_state=output["hidden_state"],
                ))

        num_target_steps = target_value.shape[-1]
        assert len(predictions) == num_target_steps, (
            'There should be as many predictions ({}) as targets ({})'.format(
                len(predictions), num_target_steps))

        accs = collections.defaultdict(list)
        # Policy is a concatenation of 3 independent blocks per ACTION_DIM
        target_policy = torch.as_tensor(target_policy, dtype=torch.float32, device=device).reshape(-1, num_target_steps, config.ACTION_CONCAT_SIZE)

        # Convert target_reward to tensor on correct device
        target_reward = torch.as_tensor(target_reward, dtype=torch.float32, device=device)

        # Terminal AlphaZero / AlphaStar formulation:
        # In games with terminal-only evaluation (intermediate rewards r_t = 0),
        # the true episodic return z in [0.0, 1.0] from the replay buffer represents the ground-truth
        # placement probability (1.0 = 1st place, 0.0 = 8th place).
        # We blend the Monte Carlo return z with the bootstrapped return via TD(lambda).
        # Default TD_LAMBDA = 1.0 (pure Monte Carlo AlphaZero formulation) prevents self-referential
        # bootstrap collapse onto an ungrounded network fixed point.
        td_lambda = float(getattr(config, 'TD_LAMBDA', 1.0))
        if td_lambda < 1.0:
            non_none_obs = next((t for t in target_obs if t is not None), None)
            if non_none_obs is not None:
                stacked = np.stack([
                    np.asarray(t, dtype=np.float32) if t is not None else np.asarray(non_none_obs, dtype=np.float32)
                    for t in target_obs
                ])
                with torch.no_grad():
                    target_output = agent.initial_inference(stacked)
                    v_t_plus_n = target_output["value"]

                discount = torch.tensor(config.DISCOUNT, device=device)
                num_steps = target_value.shape[1]
                new_target_value = torch.zeros_like(target_value)

                # Backward accumulation through unroll steps
                current_z = (discount ** bootstrap_depth) * v_t_plus_n.squeeze(-1)
                for t in reversed(range(num_steps)):
                    current_z = target_reward[:, t] + discount * current_z
                    new_target_value[:, t] = current_z

                has_target = torch.tensor([t is not None for t in target_obs], device=device).unsqueeze(1)
                blended = td_lambda * target_value + (1.0 - td_lambda) * new_target_value
                target_value = torch.where(has_target, blended, target_value)

        # Precompute split indices from ACTION_DIM
        dims = list(config.ACTION_DIM)

        # Initialize losses as tensors with proper shape
        batch_size = target_value.shape[0]
        value_loss = torch.zeros(batch_size, device=device)
        policy_loss = torch.tensor(0.0, device=device)
        heatmap_loss = torch.tensor(0.0, device=device)

        # Define loss functions: MSELoss for bounded [0, 1] probability prediction
        value_loss_fn = torch.nn.MSELoss(reduction='none')
        kl_loss_fn = torch.nn.KLDivLoss(reduction='batchmean')
        for tstep, prediction in enumerate(predictions):
            value = prediction.value
            policy_logits = prediction.policy_logits

            value_loss_step = value_loss_fn(value.squeeze(-1), target_value[:, tstep])
            value_loss += value_loss_step

            # Split logits and targets into 3 independent blocks
            logits_flat = policy_logits.view(policy_logits.shape[0], -1)
            logits_blocks = torch.split(logits_flat, dims, dim=-1)
            target_blocks = torch.split(target_policy[:, tstep], dims, dim=-1)

            # AlphaStar UPGO / Outcome Advantage Weighting:
            # 1st place (z=1.0) -> weight 1.0; 8th place (z=0.0) -> weight 0.20
            outcome_weights = 0.2 + 0.8 * torch.clamp(target_value[:, tstep], 0.0, 1.0)

            # Block 0: Action Type (Pass, Move, Buy, Sell, Reroll, Level, Item) - always active
            log_probs_type = torch.nn.functional.log_softmax(logits_blocks[0], dim=-1)
            kl_type_per_item = torch.sum(target_blocks[0] * (torch.log(target_blocks[0].clamp(min=1e-10)) - log_probs_type), dim=-1)
            type_loss = (kl_type_per_item * outcome_weights).mean()

            # Huang & Ontañón (2022): Action-Gated Policy Loss Masking
            # Determine target action type per batch element to gate target heads
            target_types = torch.argmax(target_blocks[0], dim=-1)

            # Block 1 (Target 1): Active for Buy (2), Sell (3), Level (5)
            has_target1 = (target_types == 2) | (target_types == 3) | (target_types == 5)
            if has_target1.any():
                log_probs_t1 = torch.nn.functional.log_softmax(logits_blocks[1], dim=-1)
                t1_loss_per_item = torch.sum(target_blocks[1] * (torch.log(target_blocks[1].clamp(min=1e-10)) - log_probs_t1), dim=-1)
                effective_weights = outcome_weights * has_target1.float()
                t1_loss = (t1_loss_per_item * effective_weights).sum() / has_target1.float().sum().clamp(min=1.0)
            else:
                t1_loss = torch.tensor(0.0, device=device)

            # Block 2 (Target 2): Not needed by macro actions (zero loss)
            t2_loss = torch.tensor(0.0, device=device)

            policy_loss += (type_loss + t1_loss + t2_loss)

            # AlphaStar Case B Heatmap Advantage Policy Gradient (UPGO):
            # Advantage: A_hat = z - v(s_t). Positive advantage in winning matches reinforces
            # the sampled spatial formation and item build.
            advantage = target_value[:, tstep] - value.squeeze(-1).detach()
            adv_weight = torch.clamp(0.2 + 0.8 * target_value[:, tstep] + advantage, min=0.05, max=2.0)

            # When action is Move (1): train spatial heatmap head via advantage policy gradient
            is_macro_move = (target_types == 1)
            if is_macro_move.any() and hasattr(agent, "compute_heatmaps"):
                sp_logits, _ = agent.compute_heatmaps(prediction.hidden_state)
                sp_log_probs = torch.nn.functional.log_softmax(sp_logits, dim=-1)
                sp_probs = torch.softmax(sp_logits, dim=-1)
                sp_entropy = -(sp_probs * sp_log_probs).sum(dim=-1).mean(dim=-1)
                sp_loss = -(sp_log_probs.max(dim=-1).values.mean(dim=-1) * adv_weight * is_macro_move.float()).sum() / is_macro_move.float().sum().clamp(min=1.0)
                sp_loss = sp_loss - 0.01 * sp_entropy.mean()
                heatmap_loss = heatmap_loss + 0.5 * sp_loss

            # When action is Item (6): train item heatmap head via advantage policy gradient
            is_macro_item = (target_types == 6)
            if is_macro_item.any() and hasattr(agent, "compute_heatmaps"):
                _, it_logits = agent.compute_heatmaps(prediction.hidden_state)
                it_log_probs = torch.nn.functional.log_softmax(it_logits, dim=-1)
                it_probs = torch.softmax(it_logits, dim=-1)
                it_entropy = -(it_probs * it_log_probs).sum(dim=-1).mean(dim=-1)
                it_loss = -(it_log_probs.max(dim=-1).values.mean(dim=-1) * adv_weight * is_macro_item.float()).sum() / is_macro_item.float().sum().clamp(min=1.0)
                it_loss = it_loss - 0.01 * it_entropy.mean()
                heatmap_loss = heatmap_loss + 0.5 * it_loss

            accs['value_diff'].append(torch.abs(torch.squeeze(value) - target_value[:, tstep]))

            accs['value'].append(torch.squeeze(value))
            accs['policy'].append(torch.squeeze(logits_flat))

            accs['target_value'].append(target_value[:, tstep])
            accs['target_policy'].append(target_policy[:, tstep])

        if len(combats) > 0:
            obs, results = combats
            if obs.ndim == 2:
                obs_flat = obs
            elif obs.ndim == 4:
                obs_flat = obs.reshape(obs.shape[0], -1)
            else:
                obs_flat = obs

            target_size = config.OBSERVATION_SIZE
            if obs_flat.shape[1] != target_size:
                raise ValueError(f"Combat observation size {obs_flat.shape[1]} does not match config.OBSERVATION_SIZE {target_size}!")

            output = agent.initial_inference(obs_flat)
            hidden_states = output["hidden_state"]
            hidden_flat = hidden_states.view(hidden_states.size(0), -1)

            combat_board_loss = None
            results_cpu = results.flatten()
            triplet_candidates = []
            for i in range(len(results_cpu)):
                anchor_label = results_cpu[i]
                pos_indices = np.where(results_cpu == anchor_label)[0]
                neg_indices = np.where(results_cpu != anchor_label)[0]

                pos_indices = pos_indices[pos_indices != i]
                if len(pos_indices) > 0 and len(neg_indices) > 0:
                    p = random.choice(pos_indices)
                    n = random.choice(neg_indices)
                    triplet_candidates.append((i, int(p), int(n)))

            if len(triplet_candidates) > 0:
                triplets_tensor = torch.tensor(triplet_candidates, dtype=torch.long, device=device)

                anchors = hidden_flat[triplets_tensor[:, 0]]
                positives = hidden_flat[triplets_tensor[:, 1]]
                negatives = hidden_flat[triplets_tensor[:, 2]]

                triplet_loss_fn = torch.nn.TripletMarginLoss(margin=1.0, p=2)
                combat_board_loss = triplet_loss_fn(anchors, positives, negatives)

        accs = {k: torch.stack(v, -1) for k, v in accs.items()}

        # Compute policy entropy and apply entropy bonus to prevent policy collapse
        policy_entropies = []
        for tstep, prediction in enumerate(predictions):
            logits = prediction.policy_logits
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log(probs + 1e-10)
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            policy_entropies.append(entropy)
        mean_entropy = torch.mean(torch.stack(policy_entropies))

        entropy_weight = getattr(config, 'ENTROPY_WEIGHT', 0.01)
        entropy_loss = -entropy_weight * mean_entropy

        value_weight = float(getattr(config, 'VALUE_LOSS_WEIGHT', 2.0))
        mean_loss = value_weight * value_loss.mean() + policy_loss.mean() + heatmap_loss + entropy_loss
        if len(combats) > 0 and combat_board_loss is not None:
            mean_loss += combat_board_loss.mean()
        mean_loss.register_hook(lambda grad: grad * (1 / config.UNROLL_STEPS))

        sum_accs = {k: torch.sum(a, -1) for k, a in accs.items()}

        def get_mean(k):
            return torch.mean(sum_accs[k]).detach().cpu().item()

        if summary_writer is not None:
            summary_writer.add_scalar('prediction/value', get_mean('value'), train_step)
            summary_writer.add_scalar('prediction/mean_abs_value', torch.mean(torch.abs(accs['value'])).detach().cpu().item(), train_step)
            summary_writer.add_scalar('prediction/value_variance', torch.mean(torch.var(accs['value'], dim=0)).detach().cpu().item(), train_step)
            summary_writer.add_scalar('prediction/policy_variance', torch.mean(torch.var(accs['policy'], dim=1)).detach().cpu().item(), train_step)

            summary_writer.add_scalar('target/value', get_mean('target_value'), train_step)
            summary_writer.add_scalar('target/value_variance', torch.mean(torch.var(accs['target_value'], dim=0)).detach().cpu().item(), train_step)
            summary_writer.add_scalar('target/policy_variance', torch.mean(torch.var(accs['target_policy'], dim=0)).detach().cpu().item(), train_step)

            summary_writer.add_scalar('losses/value', torch.mean(value_loss).detach().cpu().item(), train_step)
            summary_writer.add_scalar('losses/policy', torch.mean(policy_loss).detach().cpu().item(), train_step)
            summary_writer.add_scalar('losses/heatmap', heatmap_loss.detach().cpu().item(), train_step)
            summary_writer.add_scalar('losses/entropy', entropy_loss.detach().cpu().item(), train_step)
            if len(combats) > 0 and combat_board_loss is not None:
                summary_writer.add_scalar('losses/combat_contrastive', combat_board_loss.mean().detach().cpu().item(), train_step)
            summary_writer.add_scalar('losses/total', torch.mean(mean_loss).detach().cpu().item(), train_step)

            summary_writer.add_scalar('accuracy/value', -get_mean('value_diff'), train_step)
            summary_writer.add_scalar('metrics/policy_entropy', mean_entropy.detach().cpu().item(), train_step)

            value_mae = torch.mean(torch.abs(torch.squeeze(output["value"]) - target_value[:, 0]))
            summary_writer.add_scalar('metrics/value_mae', value_mae.detach().cpu().item(), train_step)

            summary_writer.flush()

        return mean_loss
