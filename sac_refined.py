import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
import os
import random
from collections import deque

# ── Hyperparameters ───────────────────────────────────────────────────────────
ENV_NAME        = "CarRacing-v3"
LR_ACTOR        = 1e-4      # lowered from 3e-4
LR_CRITIC       = 1e-4      # lowered from 3e-4
LR_ALPHA        = 3e-4
GAMMA           = 0.99
TAU             = 0.005
BUFFER_SIZE     = 300_000   # increased from 100k
BATCH_SIZE      = 512       # increased from 256
START_STEPS     = 2_000     # reduced from 5k
UPDATE_EVERY    = 1
TOTAL_STEPS     = 500_000
SAVE_INTERVAL   = 10_000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(obs):
    obs = np.asarray(obs, dtype=np.float32) / 255.0
    return np.transpose(obs, (2, 0, 1))

# ── Improved CNN Encoder ──────────────────────────────────────────────────────
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1), nn.ReLU(), # 64→128 filters
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1), nn.ReLU(), # extra layer
            nn.Flatten(),
            nn.Linear(8192, 512), nn.ReLU(),
            nn.LayerNorm(512),   # added LayerNorm for stability
        )

    def forward(self, x):
        return self.net(x)

# ── Actor ─────────────────────────────────────────────────────────────────────
LOG_STD_MIN, LOG_STD_MAX = -5, 2

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CNNEncoder()
        self.mean    = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),  # wider: 256→512
            nn.Linear(512, 3), nn.Tanh()
        )
        self.log_std = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),  # wider: 256→512
            nn.Linear(512, 3)
        )

    def forward(self, x):
        feat    = self.encoder(x)
        mean    = self.mean(feat)
        log_std = self.log_std(feat).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std     = log_std.exp()
        dist    = Normal(mean, std)
        x_t     = dist.rsample()
        action  = torch.tanh(x_t)
        log_prob = dist.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        return action, log_prob

# ── Critic (twin Q-networks) ──────────────────────────────────────────────────
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = CNNEncoder()
        self.q1       = nn.Sequential(
            nn.Linear(512 + 3, 512), nn.ReLU(),  # wider: 256→512
            nn.Linear(512, 1)
        )
        self.encoder2 = CNNEncoder()
        self.q2       = nn.Sequential(
            nn.Linear(512 + 3, 512), nn.ReLU(),  # wider: 256→512
            nn.Linear(512, 1)
        )

    def forward(self, obs, action):
        f1 = self.encoder1(obs)
        f2 = self.encoder2(obs)
        q1 = self.q1(torch.cat([f1, action], dim=-1))
        q2 = self.q2(torch.cat([f2, action], dim=-1))
        return q1, q2

# ── Replay Buffer ─────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def add(self, obs, action, reward, next_obs, done):
        self.buf.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(obs)).to(device),
            torch.FloatTensor(np.array(actions)).to(device),
            torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(device),
            torch.FloatTensor(np.array(next_obs)).to(device),
            torch.FloatTensor(np.array(dones)).unsqueeze(1).to(device),
        )

    def __len__(self):
        return len(self.buf)

# ── SAC Update ────────────────────────────────────────────────────────────────
def soft_update(target, source, tau):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tau * sp.data + (1 - tau) * tp.data)

def sac_update(actor, critic, critic_target, log_alpha,
               actor_opt, critic_opt, alpha_opt,
               replay, target_entropy):
    obs, actions, rewards, next_obs, dones = replay.sample(BATCH_SIZE)
    alpha = log_alpha.exp().detach()

    with torch.no_grad():
        next_action, next_log_prob = actor(next_obs)
        q1_next, q2_next = critic_target(next_obs, next_action)
        q_next   = torch.min(q1_next, q2_next) - alpha * next_log_prob
        q_target = rewards + GAMMA * (1 - dones) * q_next

    q1, q2 = critic(obs, actions)
    critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
    critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()

    new_action, log_prob = actor(obs)
    q1_new, q2_new = critic(obs, new_action)
    actor_loss = (alpha * log_prob - torch.min(q1_new, q2_new)).mean()
    actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()

    alpha_loss = -(log_alpha * (log_prob + target_entropy).detach()).mean()
    alpha_opt.zero_grad(); alpha_loss.backward(); alpha_opt.step()

    soft_update(critic_target, critic, TAU)
    return critic_loss.item(), actor_loss.item(), log_alpha.exp().item()

# ── Plotting ──────────────────────────────────────────────────────────────────
def save_plots(ep_rewards, critic_losses, actor_losses, alphas):
    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("SAC Refined Training on CarRacing-v3", fontsize=14)

    def smooth(x, w=10):
        return np.convolve(x, np.ones(w)/w, mode='valid') if len(x) >= w else x

    axes[0,0].plot(ep_rewards, alpha=0.3, color='steelblue', label='raw')
    if len(ep_rewards) >= 10:
        axes[0,0].plot(smooth(ep_rewards), color='steelblue', label='smoothed')
    axes[0,0].set_title("Episode Reward"); axes[0,0].set_xlabel("Episode")
    axes[0,0].set_ylabel("Reward"); axes[0,0].legend()

    axes[0,1].plot(critic_losses, color='green', alpha=0.7)
    axes[0,1].set_title("Critic Loss"); axes[0,1].set_xlabel("Update")
    axes[0,1].set_ylabel("Loss")

    axes[1,0].plot(actor_losses, color='red', alpha=0.7)
    axes[1,0].set_title("Actor Loss"); axes[1,0].set_xlabel("Update")
    axes[1,0].set_ylabel("Loss")

    axes[1,1].plot(alphas, color='purple', alpha=0.7)
    axes[1,1].set_title("Entropy Coefficient (Alpha)"); axes[1,1].set_xlabel("Update")
    axes[1,1].set_ylabel("Alpha")

    plt.tight_layout()
    plt.savefig("plots/training_curves.png", dpi=150)
    plt.close()
    print("  → plots saved to plots/training_curves.png")

# ── Main ──────────────────────────────────────────────────────────────────────
def train():
    env = gym.make(ENV_NAME, continuous=True)
    actor         = Actor().to(device)
    critic        = Critic().to(device)
    critic_target = Critic().to(device)
    critic_target.load_state_dict(critic.state_dict())

    log_alpha      = torch.tensor(0.0, requires_grad=True, device=device)
    target_entropy = -3.0

    actor_opt  = optim.Adam(actor.parameters(),  lr=LR_ACTOR)
    critic_opt = optim.Adam(critic.parameters(), lr=LR_CRITIC)
    alpha_opt  = optim.Adam([log_alpha],          lr=LR_ALPHA)

    replay = ReplayBuffer(BUFFER_SIZE)

    ep_rewards, critic_losses, actor_losses, alphas = [], [], [], []
    obs_raw, _ = env.reset()
    obs        = preprocess(obs_raw)
    ep_reward  = 0.0
    total_steps= 0

    print(f"Starting refined SAC training for {TOTAL_STEPS:,} timesteps...\n")

    while total_steps < TOTAL_STEPS:
        if total_steps < START_STEPS:
            action = env.action_space.sample()
            obs_action = action
        else:
            with torch.no_grad():
                obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(device)
                action, _ = actor(obs_t)
                obs_action = action.squeeze(0).cpu().numpy()
                obs_action[1] = np.clip(obs_action[1], 0, 1)
                obs_action[2] = np.clip(obs_action[2], 0, 1)

        next_obs_raw, reward, terminated, truncated, _ = env.step(obs_action)
        done     = terminated or truncated
        next_obs = preprocess(next_obs_raw)

        replay.add(obs, obs_action if total_steps < START_STEPS else action.squeeze(0).cpu().numpy(),
                   reward, next_obs, float(done))

        obs        = next_obs
        ep_reward += reward
        total_steps += 1

        if len(replay) >= BATCH_SIZE and total_steps >= START_STEPS:
            cl, al, a = sac_update(actor, critic, critic_target, log_alpha,
                                   actor_opt, critic_opt, alpha_opt,
                                   replay, target_entropy)
            critic_losses.append(cl)
            actor_losses.append(al)
            alphas.append(a)

        if done:
            ep_rewards.append(ep_reward)
            print(f"  Episode {len(ep_rewards):4d} | Steps {total_steps:7,} | Reward {ep_reward:7.1f}")
            obs_raw, _ = env.reset()
            obs = preprocess(obs_raw)
            ep_reward = 0.0
            if len(ep_rewards) % 5 == 0:
                save_plots(ep_rewards, critic_losses, actor_losses, alphas)

        if total_steps % SAVE_INTERVAL == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()},
                       f"checkpoints/sac_refined_step{total_steps}.pt")
            print(f"  ✓ Checkpoint saved at step {total_steps:,}")

    env.close()
    save_plots(ep_rewards, critic_losses, actor_losses, alphas)
    torch.save({"actor": actor.state_dict()}, "sac_refined_final.pt")
    print("\nTraining complete!")

if __name__ == "__main__":
    train()
