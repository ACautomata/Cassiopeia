"""Self-contained CleanRL-style PPO rollout collection and update."""

from __future__ import annotations

import numpy as np
import torch

from pyxis.core.actions import ACTION_LABELS


class RolloutCollector:
    """Collect fixed-length training trajectories and compute per-page GAE.

    Every page is a separate trajectory: advantages are computed inside one
    page only and never cross a reset boundary. The terminal reward is settled
    by the environment on the last transition (including all step costs), and
    the episode ends there (terminated or truncated at max steps), so there is
    no bootstrap value after the boundary. Works for both the stochastic PPO
    policy and deterministic baseline policies.
    """

    def _select(self, env, policy, observation, info):
        if hasattr(policy, "distribution_and_value"):
            with torch.no_grad():
                dist, value = policy.distribution_and_value(observation)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            return int(action.item()), float(log_prob.item()), float(value.item())
        if getattr(policy, "needs_action_reports", False):
            info = dict(info)
            info["action_reports"] = env.action_reports()
        return int(policy.act(observation, info)), 0.0, 0.0

    def collect(self, env, policy, page_indices, config, iteration: int):
        all_obs: dict[str, list[np.ndarray]] = {
            "preview": [],
            "action_history": [],
            "remaining_steps": [],
        }
        actions: list[int] = []
        log_probs: list[float] = []
        values: list[float] = []
        rewards: list[float] = []
        dones: list[bool] = []
        advantages: list[float] = []
        returns: list[float] = []
        trajectories: list[dict] = []

        if hasattr(policy, "eval"):
            policy.eval()
        for page_index in page_indices:
            obs, reset_info = env.reset(page_index=int(page_index))
            info = reset_info
            ep_obs: list[dict] = []
            ep_actions: list[int] = []
            ep_log_probs: list[float] = []
            ep_values: list[float] = []
            ep_rewards: list[float] = []
            ep_dones: list[bool] = []
            statuses: list[str] = []
            tool_reports: list[dict] = []
            step_costs: list[float] = []
            last_info = info
            for _ in range(config.max_steps):
                action_int, log_prob, value = self._select(
                    env, policy, obs, info
                )
                next_obs, reward, terminated, truncated, step_info = env.step(action_int)
                done = bool(terminated or truncated)
                ep_obs.append(obs)
                ep_actions.append(action_int)
                ep_log_probs.append(log_prob)
                ep_values.append(value)
                ep_rewards.append(float(reward))
                ep_dones.append(done)
                statuses.append(str(step_info.get("action_status")))
                before = step_info.get("degradation_before") or {}
                after = step_info.get("degradation_after") or {}
                tool_reports.append(
                    {
                        "action": step_info.get("action"),
                        "status": step_info.get("action_status"),
                        "reason": step_info.get("reason"),
                        "degradation_before": before,
                        "degradation_after": after,
                        "estimated_gain": float(
                            before.get("total", 0.0) - after.get("total", 0.0)
                        ),
                    }
                )
                step_costs.append(float(config.step_cost))
                last_info = step_info
                obs = next_obs
                info = step_info
                if done:
                    break

            length = len(ep_rewards)
            ep_advantages = np.zeros(length, dtype=np.float32)
            last_gae = 0.0
            next_value = 0.0
            for t in reversed(range(length)):
                nonterminal = 0.0 if ep_dones[t] else 1.0
                delta = (
                    ep_rewards[t]
                    + config.gamma * next_value * nonterminal
                    - ep_values[t]
                )
                last_gae = delta + config.gamma * config.gae_lambda * nonterminal * last_gae
                ep_advantages[t] = last_gae
                next_value = ep_values[t]
            ep_returns = ep_advantages + np.asarray(ep_values, dtype=np.float32)

            for t in range(length):
                for key in all_obs:
                    all_obs[key].append(ep_obs[t][key])
                actions.append(ep_actions[t])
                log_probs.append(ep_log_probs[t])
                values.append(ep_values[t])
                rewards.append(ep_rewards[t])
                dones.append(ep_dones[t])
                advantages.append(float(ep_advantages[t]))
                returns.append(float(ep_returns[t]))

            trajectories.append(
                {
                    "iteration": int(iteration),
                    "page_index": int(page_index),
                    "sample_id": reset_info.get("sample_id"),
                    "sample_group": reset_info.get("sample_group"),
                    "sample_split": reset_info.get("sample_split"),
                    "actions": [ACTION_LABELS[action] for action in ep_actions],
                    "action_statuses": statuses,
                    "tool_reports": tool_reports,
                    "step_costs": step_costs,
                    "steps_used": length,
                    "termination_reason": last_info.get("termination_reason"),
                    "reward": float(ep_rewards[-1]) if ep_rewards else 0.0,
                    "reward_components": last_info.get("reward_components"),
                }
            )

        batch = {
            "obs": {key: np.stack(value) for key, value in all_obs.items()},
            "actions": np.asarray(actions, dtype=np.int64),
            "log_probs": np.asarray(log_probs, dtype=np.float32),
            "values": np.asarray(values, dtype=np.float32),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "dones": np.asarray(dones, dtype=bool),
            "advantages": np.asarray(advantages, dtype=np.float32),
            "returns": np.asarray(returns, dtype=np.float32),
        }
        return batch, trajectories


class PpoUpdater:
    """Run PPO epochs over one rollout batch and return averaged update stats."""

    def update(self, policy, optimizer, batch, config, rng) -> dict:
        policy.train()
        actions = torch.as_tensor(batch["actions"], dtype=torch.long)
        old_log_probs = torch.as_tensor(batch["log_probs"], dtype=torch.float32)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32)
        advantages = torch.as_tensor(batch["advantages"], dtype=torch.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch_size = len(actions)
        num_minibatches = max(1, min(int(config.num_minibatches), batch_size))
        stats: list[dict] = []
        for _ in range(int(config.update_epochs)):
            indices = rng.permutation(batch_size)
            for minibatch in np.array_split(indices, num_minibatches):
                if len(minibatch) == 0:
                    continue
                mb_obs = {
                    key: value[minibatch] for key, value in batch["obs"].items()
                }
                dist, value = policy.distribution_and_value(mb_obs)
                new_log_probs = dist.log_prob(actions[minibatch])
                entropy = dist.entropy().mean()
                log_ratio = new_log_probs - old_log_probs[minibatch]
                ratio = log_ratio.exp()
                mb_advantages = advantages[minibatch]
                policy_loss = torch.max(
                    -mb_advantages * ratio,
                    -mb_advantages
                    * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef),
                ).mean()
                value_loss = 0.5 * ((value - returns[minibatch]) ** 2).mean()
                loss = (
                    policy_loss
                    - config.ent_coef * entropy
                    + config.vf_coef * value_loss
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = (
                        ((ratio - 1.0).abs() > config.clip_coef).float().mean().item()
                    )
                stats.append(
                    {
                        "policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy.item()),
                        "approx_kl": float(approx_kl),
                        "clip_fraction": float(clip_fraction),
                    }
                )
        return {
            key: float(np.mean([item[key] for item in stats])) if stats else 0.0
            for key in (
                "policy_loss",
                "value_loss",
                "entropy",
                "approx_kl",
                "clip_fraction",
            )
        }
