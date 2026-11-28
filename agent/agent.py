import numpy as np
import torch as T
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np


# actor network
class ActorNetwork(nn.Module):
    def __init__(self, input_dims, fc1_dims, fc2_dims, n_actions):
        super(ActorNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        
        self.fc1 = nn.Linear(*self.input_dims, self.fc1_dims)
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.mu = nn.Linear(self.fc2_dims, self.n_actions)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        prob = self.fc1(state)
        prob = F.relu(prob)
        prob = self.fc2(prob)
        prob = F.relu(prob)

        mu = T.tanh(self.mu(prob))

        return mu

    def load_checkpoint(self, path=""):
        print('... loading checkpoint ...')
        self.load_state_dict(T.load(path))

# agent class
class Agent():
    def __init__(self, model_path="", input_dims=(489,), n_actions=2, layer1_size=512, layer2_size=512):
        self.max_action = [1.0] * 2
        self.min_action = [0.0] * 2
        self.n_actions = n_actions

        self.actor = ActorNetwork(input_dims, layer1_size, layer2_size, n_actions=n_actions)
        self.actor.load_checkpoint(model_path)

    def choose_action(self, observation):
        # tensorize the state
        state = T.tensor(observation, dtype=T.float).to(self.actor.device)
        # forward
        mu_prime = self.actor.forward(state).to(self.actor.device)
        # clamp
        mu_prime = T.clamp(mu_prime, self.min_action[0], self.max_action[0])
        # return (linear, angular)
        return mu_prime.cpu().detach().numpy()



agent = Agent(model_path="/home/mzffr/Projects/mapless_navigation_rl_algorithms/td3/logs_v2/ep_54000/actor_td3_ep54000")

for i in range(128):
    laser = [1.0] * 360
    orientation = [0.0] * 128
    orientation[i] = 1.0
    distance = [1.0]
    
    input = laser + orientation + distance
    action = agent.choose_action(input)
    linear, angular = action
    print("degree: {}/{} linear: {:.4f} angular: {:.4f}".format(i, 128, linear, angular))




