import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from old_code.utils import soft_update, hard_update


class Swish(nn.Module):
    def __init__(self, inplace=True):
        super(Swish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        if self.inplace:
            x.mul_(torch.sigmoid(x))
            return x
        else:
            return x * torch.sigmoid(x)


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=1, stride=1):
        super(ConvLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, stride, atom_row):
        super(ResBlock, self).__init__()
        layers = []
        conv_inchannel = in_channels
        conv_stride = stride
        for _ in range(num_blocks):
            layers.append(ConvLayer(conv_inchannel, out_channels, 3, stride=conv_stride))
            layers.append(nn.LayerNorm([out_channels, atom_row, atom_row]))
            conv_inchannel = out_channels
        self.blocks = nn.Sequential(*layers)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        out = self.blocks(x)
        if self.shortcut is not None:
            x = self.shortcut(x)
        out = out + x
        return F.relu(out)


class Actor_CNN(nn.Module):
    def __init__(self, in_channels, out_channels, atom_total, power_dim, atom_single):
        super(Actor_CNN, self).__init__()
        self.atom_total = atom_total
        self.resblock1 = ResBlock(in_channels, out_channels, num_blocks=2, stride=1, atom_row=int(np.sqrt(atom_single)))
        self.resblock2 = ResBlock(out_channels, out_channels, num_blocks=2, stride=1, atom_row=int(np.sqrt(atom_single)))
        self.avgpool = nn.AdaptiveAvgPool2d(3)
        self.fc1 = nn.Linear(out_channels * 9, atom_total * 3)
        self.fc2 = nn.Linear(atom_total * 3, 2 * atom_total)
        self.fc = nn.Linear(out_channels * 9, 2 * atom_total)

        self.linear1 = nn.Linear(power_dim + 1, 100)
        self.linear2 = nn.Linear(100, 50)
        self.linear3 = nn.Linear(50, power_dim)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-2)
    def forward(self, x, p):
        # print('input shape: ', x.shape)
        x = self.resblock1(x)
        # print('first block: ', x.shape)
        x = self.resblock2(x)
        # print('second block: ', x.shape)
        x = self.avgpool(x)
        # print('pool shape: ', x.shape)
        x = torch.flatten(x, 1)
        # print('flatten: ', x.shape)
        # x = self.fc1(x)
        # x = self.fc2(x)
        x = self.fc(x)
        # print('dense: ', x.shape)

        phase_out = torch.tanh(x)
        phase = torch.angle(phase_out[:, :self.atom_total] + 1j * phase_out[:, self.atom_total:])
        ris = torch.exp(1j * phase)
        real = ris.real
        imag = ris.imag
        # out = torch.cat((real, imag), 1)

        y = self.LeakyReLU(self.linear1(p))
        y = self.LeakyReLU(self.linear2(y))
        y = F.softmax(self.linear3(y), 1)
        out = torch.cat((real, imag, y), 1)
        return out


class Actor(nn.Module):
    def __init__(self, input_size, output_size, atom_total, power_dim):
        super(Actor, self).__init__()
        self.atom_total = atom_total
        self.power_dim = power_dim
        self.swish = Swish()
        self.linear1 = nn.Linear(input_size, input_size * 2)
        self.bn1 = nn.LayerNorm(input_size * 2)

        self.linear2 = nn.Linear(input_size * 2, input_size * 4)
        self.bn2 = nn.LayerNorm(input_size * 4)

        self.linear3 = nn.Linear(input_size * 4, input_size)
        self.bn3 = nn.LayerNorm(input_size)

        self.output_layer = nn.Linear(input_size, output_size)

        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.xavier_normal_(self.linear2.weight)
        nn.init.xavier_normal_(self.linear3.weight)
        nn.init.xavier_normal_(self.output_layer.weight)

    def forward(self, s):
        x = F.relu(self.linear1(s))
        x = self.bn1(x)
        x = F.relu(self.linear2(x))
        x = self.bn2(x)
        x = F.relu(self.linear3(x))
        x = self.bn3(x)

        x = self.output_layer(x)
        phase_out = torch.tanh(x[:, :-self.power_dim])
        phase = torch.angle(phase_out[:, :self.atom_total] + 1j * phase_out[:, self.atom_total:])
        ris = torch.exp(1j * phase)
        real = ris.real
        imag = ris.imag
        # out = torch.cat((real, imag), 1)

        power = torch.softmax(x[:, -self.power_dim:], 1)
        out = torch.cat((real, imag, power), 1)
        return out


class Critic(nn.Module):
    def __init__(self, input_size, hidden_size, s_size, a_size):
        super().__init__()
        self.branch1 = nn.Linear(s_size, input_size)
        self.branch2 = nn.Linear(a_size, input_size)
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear1.weight.data.normal_(0, 0.1)  # initialization
        self.bn1 = nn.LayerNorm(hidden_size)

        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear2.weight.data.normal_(0, 0.1)  # initialization
        self.bn2 = nn.LayerNorm(hidden_size)

        self.linear3 = nn.Linear(hidden_size, 1)
        self.linear3.weight.data.normal_(0, 0.01)  # initialization
        self.bn3 = nn.LayerNorm(1)

        self.linear4 = nn.Linear(hidden_size, hidden_size * 2)
        self.linear4.weight.data.normal_(0, 0.01)  # initialization
        self.bn4 = nn.LayerNorm(hidden_size * 2)

        self.linear5 = nn.Linear(hidden_size * 2, hidden_size)
        self.bn5 = nn.LayerNorm(hidden_size)

        self.linear6 = nn.Linear(hidden_size, 1)

        self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-2)

    def forward(self, s, a):
        x = self.LeakyReLU(self.branch1(s) + self.branch2(a))
        # x = torch.cat([s, a], 1)
        x = self.LeakyReLU(self.linear1(x))
        x = self.bn1(x)
        x = self.LeakyReLU(self.linear2(x))
        x = self.bn2(x)
        # x = self.dropout1(x)

        x = self.linear3(x)

        # x = self.LeakyReLU(self.linear4(x))
        # x = self.bn4(x)
        # x = self.LeakyReLU(self.linear5(x))
        # x = self.bn5(x)
        # x = self.linear6(x)

        return x


class DDPGAgent(object):
    def __init__(self, **kwargs):
        """
        :param kwargs: s_dim, a_dim, atom_total, power_dim, critic_hidden_dim
        actor_lr, critic_lr, memory_capacity, batch_size, gamma, tau
        """
        for key, value in kwargs.items():
            setattr(self, key, value)

        self.actor = Actor(self.s_dim, self.a_dim, self.atom_total, self.power_dim).to(self.device)
        self.actor_target = Actor(self.s_dim, self.a_dim, self.atom_total, self.power_dim).to(self.device)
        self.critic = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_target = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(
            self.device)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=self.lr_init)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=self.lr_init)
        self.memory = np.zeros(
            (self.memory_capacity, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32
        )  # current state + next state + action + reward
        hard_update(self.actor_target, self.actor)  # Make sure target is with the same weight
        hard_update(self.critic_target, self.critic)
        self.pointer = 0

        self.scheduler_actor = lr_scheduler.ReduceLROnPlateau(self.actor_optim, mode='min', factor=0.8,
                                                                    patience=200, verbose=True, threshold=0.0001,
                                                                    threshold_mode='rel', cooldown=500, min_lr=1e-6,
                                                                    eps=1e-06)
        self.scheduler_critic = lr_scheduler.ReduceLROnPlateau(self.critic_optim, mode='min', factor=0.8,
                                                                    patience=200, verbose=False, threshold=0.0001,
                                                                    threshold_mode='rel', cooldown=500, min_lr=1e-6,
                                                                    eps=1e-06)

        # self.scheduler_actor = lr_scheduler.StepLR(self.actor_optim, step_size=1000, gamma=0.8, verbose=True)
        # self.scheduler_critic = lr_scheduler.StepLR(self.critic_optim, step_size=1000, gamma=0.8, verbose=False)

    def choose_action(self, s0):
        s0 = torch.tensor(s0, dtype=torch.float).unsqueeze(0).to(self.device)
        self.actor.eval()
        a0 = self.actor(s0).cpu().data.numpy().flatten()
        self.actor.train()
        return a0

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % self.memory_capacity
        self.memory[index, :] = transition
        self.pointer += 1

    def reset_transition(self):
        self.memory = np.zeros(
            (self.memory_capacity, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32
        )  # current state + next state + action + reward
        self.pointer = 0

    def learn(self):
        # Sample batch
        samples_index = np.random.choice(self.memory_capacity, size=self.batch_size, replace=False)
        data = self.memory[samples_index, :]
        state = data[:, :self.s_dim]
        action = data[:, self.s_dim:self.s_dim + self.a_dim]
        reward = data[:, -self.s_dim - 1:-self.s_dim]
        next_state = data[:, -self.s_dim:]

        s0 = torch.FloatTensor(state).to(self.device)
        a0 = torch.FloatTensor(action).to(self.device)
        r1 = torch.FloatTensor(reward).to(self.device)
        s1 = torch.FloatTensor(next_state).to(self.device)

        # Compute the target Q value
        target_Q = self.critic_target(s1, self.actor_target(s1))
        target_Q = r1 + (self.gamma * target_Q).detach()

        # Get current Q estimate
        current_Q = - self.critic(s0, a0)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q, target_Q)

        # Optimize the critic
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # Compute actor loss
        actor_loss = self.critic(s0, self.actor(s0)).mean()

        # Optimize the actor
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # Update the frozen target models
        soft_update(self.actor_target, self.actor, self.tau)
        soft_update(self.critic_target, self.critic, self.tau)

        # Update the learning rates
        self.scheduler_critic.step(critic_loss)
        self.scheduler_actor.step(actor_loss)


class DDPGCNN(object):
    def __init__(self, **kwargs):
        """
        :param kwargs: s_dim, a_dim, atom_total, power_dim, critic_hidden_dim
        actor_lr, critic_lr, memory_capacity, batch_size, gamma, tau
        """
        for key, value in kwargs.items():
            setattr(self, key, value)

        self.actor = Actor_CNN(self.layers * 2, 64, self.atom_total,
                               self.power_dim, self.atom_total / self.layers).to(self.device)
        self.actor_target = Actor_CNN(self.layers * 2, 64, self.atom_total,
                                      self.power_dim, self.atom_total / self.layers).to(self.device)
        # self.actor = Actor_CNN(self.layers * 2, 128, self.atom_total, self.power_dim).to(self.device)
        # self.actor_target = Actor_CNN(self.layers * 2, 128, self.atom_total, self.power_dim).to(self.device)
        self.critic = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_target = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(
            self.device)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=self.lr_init)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=self.lr_init)
        self.memory = np.zeros(
            (self.memory_capacity, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32
        )  # current state + next state + action + reward
        hard_update(self.actor_target, self.actor)  # Make sure target is with the same weight
        hard_update(self.critic_target, self.critic)
        self.pointer = 0

        # 梯度裁剪
        # torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1)
        # torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1)

        self.scheduler_actor = lr_scheduler.ReduceLROnPlateau(self.actor_optim, mode='min', factor=0.9,
                                                              patience=200, verbose=False, threshold=0.0001,
                                                              threshold_mode='rel', cooldown=500, min_lr=1e-6,
                                                              eps=1e-06)
        self.scheduler_critic = lr_scheduler.ReduceLROnPlateau(self.critic_optim, mode='min', factor=0.9,
                                                               patience=200, verbose=False, threshold=0.0001,
                                                               threshold_mode='rel', cooldown=500, min_lr=1e-6,
                                                               eps=1e-06)

    def choose_action(self, s0):
        s0 = torch.tensor(s0, dtype=torch.float).unsqueeze(0).to(self.device)
        cnn_input, remain = self.extract_s(s0)
        self.actor.eval()
        a0 = self.actor(cnn_input, remain).cpu().data.numpy().flatten()
        self.actor.train()
        return a0

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % self.memory_capacity
        self.memory[index, :] = transition
        self.pointer += 1

    def reset_transition(self):
        self.memory = np.zeros(
            (self.memory_capacity, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32
        )  # current state + next state + action + reward
        self.pointer = 0

    def extract_s(self, s0):
        s0_ris_real, s0_ris_imag = s0[:, :self.atom_total], s0[:, self.atom_total: self.atom_total * 2]
        s0_remain = s0[:, self.atom_total * 2:]
        cnn_input = torch.cat(
            (torch.reshape(s0_ris_real, (-1, self.layers, int(np.sqrt(self.atoms_num)), int(np.sqrt(self.atoms_num)))),
             torch.reshape(s0_ris_imag, (-1, self.layers, int(np.sqrt(self.atoms_num)), int(np.sqrt(self.atoms_num))))),
            1
        )
        return cnn_input, s0_remain

    def learn(self):
        # Sample batch
        samples_index = np.random.choice(self.memory_capacity, size=self.batch_size, replace=False)
        data = self.memory[samples_index, :]
        state = data[:, :self.s_dim]
        action = data[:, self.s_dim:self.s_dim + self.a_dim]
        reward = data[:, -self.s_dim - 1:-self.s_dim]
        next_state = data[:, -self.s_dim:]

        s0 = torch.FloatTensor(state).to(self.device)
        a0 = torch.FloatTensor(action).to(self.device)
        r1 = torch.FloatTensor(reward).to(self.device)
        s1 = torch.FloatTensor(next_state).to(self.device)
        cnn_input_0, s0_remain = self.extract_s(s0)
        cnn_input_1, s1_remain = self.extract_s(s1)

        # Compute the target Q value
        target_Q = self.critic_target(s1, self.actor_target(cnn_input_1, s1_remain))
        target_Q = r1 + (self.gamma * target_Q).detach()

        # Get current Q estimate
        current_Q = - self.critic(s0, a0)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q, target_Q)

        # Optimize the critic
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # Compute actor loss
        actor_loss = self.critic(s0, self.actor(cnn_input_0, s0_remain)).mean()

        # Optimize the actor
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # Update the frozen target models
        soft_update(self.actor_target, self.actor, self.tau)
        soft_update(self.critic_target, self.critic, self.tau)

        # Update the learning rates
        self.scheduler_critic.step(critic_loss)
        self.scheduler_actor.step(actor_loss)


class TD3CNN:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

        self.actor = Actor_CNN(self.layers * 2, 128, self.atom_total, self.power_dim).to(self.device)
        self.actor_target = Actor_CNN(self.layers * 2, 128, self.atom_total, self.power_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.lr_init)

        self.critic_1 = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_2 = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_target_1 = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_target_2 = Critic(self.s_dim + self.a_dim, self.critic_hidden_dim, self.s_dim, self.a_dim).to(self.device)
        self.critic_optimizer_1 = optim.Adam(self.critic_1.parameters(), lr=self.lr_init)
        self.critic_optimizer_2 = optim.Adam(self.critic_2.parameters(), lr=self.lr_init)

        hard_update(self.actor_target, self.actor)
        hard_update(self.critic_target_1, self.critic_1)
        hard_update(self.critic_target_2, self.critic_2)
        self.memory = np.zeros(
            (self.memory_capacity, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32
        )  # current state + next state + action + reward
        self.pointer = 0
        self.total_it = 0
        self.policy_freq = 10

    def choose_action(self, state):
        state = torch.tensor(state, dtype=torch.float).unsqueeze(0).to(self.device)
        cnn_input, remain = self.extract_s(state)
        self.actor.eval()
        action = self.actor(cnn_input, remain).cpu().data.numpy().flatten()
        self.actor.train()
        return action

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % self.memory_capacity
        self.memory[index, :] = transition
        self.pointer += 1

    def extract_s(self, s0):
        s0_ris_real, s0_ris_imag = s0[:, :self.atom_total], s0[:, self.atom_total: self.atom_total * 2]
        s0_remain = s0[:, self.atom_total * 2:]
        cnn_input = torch.cat(
            (torch.reshape(s0_ris_real, (-1, self.layers, int(np.sqrt(self.atoms_num)), int(np.sqrt(self.atoms_num)))),
             torch.reshape(s0_ris_imag, (-1, self.layers, int(np.sqrt(self.atoms_num)), int(np.sqrt(self.atoms_num))))),
            1
        )
        return cnn_input, s0_remain

    def learn(self):
        samples_index = np.random.choice(self.memory_capacity, size=self.batch_size, replace=False)
        data = self.memory[samples_index, :]
        state = data[:, :self.s_dim]
        action = data[:, self.s_dim:self.s_dim + self.a_dim]
        reward = data[:, -self.s_dim - 1:-self.s_dim]
        next_state = data[:, -self.s_dim:]

        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        cnn_input, remain = self.extract_s(state)
        cnn_input_next, remain_next = self.extract_s(next_state)

        # Critic Update
        with torch.no_grad():
            next_action = self.actor_target(cnn_input_next, remain_next)
        noise = torch.normal(0, 1, size=next_action.size()).to(self.device)
        noise = torch.clamp(noise, -1, 1)
        next_action_noise = next_action[:, :-self.power_dim] + noise[:, :-self.power_dim]
        next_action_noise = torch.clamp(next_action_noise, -3, 3)
        phase = torch.angle(next_action_noise[:, :self.atom_total] +
                         1j * next_action_noise[:, self.atom_total:])
        new_a = torch.exp(1j * phase)
        # print(new_a.shape)
        # print(next_action[:, -self.power_dim].shape)
        next_action = torch.hstack((new_a.real, new_a.imag, next_action[:, -self.power_dim:]))

        target_Q1 = self.critic_target_1(next_state, next_action)
        target_Q2 = self.critic_target_2(next_state, next_action)
        target_Q = torch.min(target_Q1, target_Q2)
        target_Q = reward + (self.gamma * target_Q)

        current_Q1 = self.critic_1(state, action)
        current_Q2 = self.critic_2(state, action)

        critic_loss_1 = nn.MSELoss()(current_Q1, target_Q.detach())
        critic_loss_2 = nn.MSELoss()(current_Q2, target_Q.detach())

        self.critic_optimizer_1.zero_grad()
        critic_loss_1.backward()
        self.critic_optimizer_1.step()

        self.critic_optimizer_2.zero_grad()
        critic_loss_2.backward()
        self.critic_optimizer_2.step()

        # Actor Update
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic_1(state, self.actor(cnn_input, remain)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Target Update
            soft_update(self.actor_target, self.actor, self.tau)
            soft_update(self.critic_target_1, self.critic_1, self.tau)
            soft_update(self.critic_target_2, self.critic_2, self.tau)

        self.total_it += 1

