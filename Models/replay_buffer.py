import numpy as np
import config
from typing import List, Any, Optional, Union, Dict, Callable


class ReplayBuffer:
    def __init__(self, global_buffer: Optional[Any] = None, action_to_policy: Optional[Callable] = None):
        self.observations = []
        self.actions = []
        self.values = []
        self.rewards = []
        self.policys = []

        # Create or use provided global buffer
        if global_buffer is None:
            from Models.global_buffer import GlobalBuffer
            self.global_buffer = GlobalBuffer(action_to_policy=action_to_policy)
        else:
            self.global_buffer = global_buffer
            # If a converter was provided, set it on the existing global buffer if it doesn't have one
            if action_to_policy is not None and hasattr(self.global_buffer, 'action_to_policy'):
                if self.global_buffer.action_to_policy is None:
                    self.global_buffer.action_to_policy = action_to_policy

    def reset(self):
        self.observations = []
        self.actions = []
        self.values = []
        self.rewards = []
        self.policys = []

    def store_step(self, observation=None, policy=None, value=0, action=None, reward=0):
        # Normalize action to canonical 3D [type, t1, t2] for replay buffer storage
        if hasattr(action, '__getitem__') and len(action) >= 3:
            clean_action = [int(action[0]), int(action[1]), int(action[2])]
        else:
            clean_action = [0, 0, 0]
        if policy is None and self.global_buffer is not None:
            converter = getattr(self.global_buffer, 'action_to_policy', None)
            if converter is not None:
                from Models.action_conversion import is_3d_action
                if is_3d_action(clean_action):
                    policy = converter(clean_action)
        self.observations.append(observation)
        self.actions.append(clean_action)
        self.values.append(value)
        self.rewards.append(reward)
        self.policys.append(policy)

    def get_value_sequence(self):
        return self.values
    
    def set_value_sequence(self, values):
        self.values = values

    def get_len(self):
        return len(self.observations)
    
    def has_data(self) -> bool:
        """Check if buffer has data"""
        return len(self.observations) > 0
    
    def get_buffer_stats(self) -> Dict[str, Any]:
        """Get statistics for this buffer"""
        return {
            'length': self.get_len(),
            'has_data': self.has_data(),
            'num_values': len(self.get_value_sequence()),
            'num_observations': len(self.observations),
            'num_actions': len(self.actions),
            'num_rewards': len(self.rewards),
            'num_policies': len(self.policys)
        }

    def _build_replay_set(self, final_value):
        max_obs = len(self.observations)
        if max_obs == 0:
            return []

        replay_set = []
        val_scale = float(getattr(config, 'MAXIMUM_REWARD', 250.0))
        if val_scale <= 0:
            val_scale = 1.0

        final_val = float(final_value) / val_scale

        returns = np.zeros(max_obs, dtype=np.float32)
        returns[-1] = final_val
        for i in reversed(range(max_obs - 1)):
            rew = float(self.rewards[i]) / val_scale
            returns[i] = rew + config.DISCOUNT * returns[i + 1]

        dummy_action = [0, 0, 0]
        from Models.action_conversion import action_3d_to_policy
        dummy_policy = action_3d_to_policy(dummy_action)

        unroll_k = config.UNROLL_STEPS
        for start in range(max_obs):
            avail = max_obs - start
            if avail >= unroll_k:
                act_slice = list(self.actions[start : start + unroll_k])
                ret_slice = list(returns[start : start + unroll_k])
                rew_slice = list(self.rewards[start : start + unroll_k])
                pol_slice = list(self.policys[start : start + unroll_k])
                target_obs = self.observations[start + unroll_k] if (start + unroll_k < max_obs) else None
                depth = unroll_k
            else:
                pad = unroll_k - avail
                act_slice = list(self.actions[start:]) + [dummy_action] * pad
                ret_slice = list(returns[start:]) + [0.0] * pad
                rew_slice = list(self.rewards[start:]) + [0.0] * pad
                pol_slice = list(self.policys[start:]) + [dummy_policy] * pad
                target_obs = None
                depth = avail

            replay_set.append([
                self.observations[start],
                act_slice,
                ret_slice,
                rew_slice,
                pol_slice,
                target_obs,
                depth,
            ])

        return replay_set

    def move_buffer_to_global(self, final_value):
        """Move buffer to global storage"""
        replay_set = self._build_replay_set(final_value)
        if not replay_set:
            return

        if hasattr(self.global_buffer, 'store_episode_sync'):
            self.global_buffer.store_episode_sync(replay_set)
        elif hasattr(self.global_buffer, 'store_episode'):
            self.global_buffer.store_episode(replay_set)
        else:
            raise ValueError(f"Global buffer {type(self.global_buffer)} does not have a supported store method")

        self.reset()

    async def move_buffer_to_global_async(self, final_value):
        """Async version of move_buffer_to_global for better performance"""
        replay_set = self._build_replay_set(final_value)
        if not replay_set:
            return

        if hasattr(self.global_buffer, 'store_episode_async'):
            await self.global_buffer.store_episode_async(replay_set)
        else:
            self.move_buffer_to_global(final_value)
            return

        self.reset()


# Factory function for easy creation
def create_replay_buffer(use_async: bool = True, global_buffer: Optional[Any] = None,
                         action_to_policy: Optional[Callable] = None) -> ReplayBuffer:
    """
    Create a ReplayBuffer with the appropriate global buffer
    
    Args:
        use_async: Whether to use async-capable GlobalBuffer (True) or basic version (False)
        global_buffer: Optional existing global buffer
        action_to_policy: Optional function to convert 3D actions to policy format
    
    Returns:
        ReplayBuffer instance
    """
    if global_buffer is not None:
        return ReplayBuffer(global_buffer)
    else:
        # Always use GlobalBuffer now since it supports both sync and async
        from Models.global_buffer import GlobalBuffer
        buffer = GlobalBuffer(action_to_policy=action_to_policy)
        return ReplayBuffer(buffer)
