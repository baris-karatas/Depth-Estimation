import numpy as np
import torch as T
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
import cv2 as cv

from env import Environment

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
    def __init__(self, model_path="", input_dims=(489,), n_actions=2, layer1_size=512, layer2_size=512, render = False):
        self.max_action = [1.0] * 2
        self.min_action = [0.0] * 2
        self.n_actions = n_actions
        self.render_flag = render

        self.actor = ActorNetwork(input_dims, layer1_size, layer2_size, n_actions=n_actions)
        self.actor.load_checkpoint(model_path)
        
        self.env = Environment(map_path='/home/mzffr/Projects/mapless_navigation_env_cpp/maps/TrainMapBasic.png')
        
    def get_action(self, observation):
        action = self._choose_action(observation)
        
        laser_vals = observation[:360]
        target_orientation = observation[360:128]
        target_distance = observation[-1]
        
        for i in range(len(laser_vals)):
            laser_vals[i] = laser_vals[i] * 100
        
        # print(len(laser_vals))
        if self.render_flag:
            """done = self.env.step(action)
            if done:
                self.env.reset()"""
            img = self.env.render(laser_vals)
            # cv.imshow("Sim2d", img)
            # cv.waitKey(10)
            return action, img
        else:
            return action

    def _choose_action(self, observation):
        # tensorize the state
        state = T.tensor(observation, dtype=T.float).to(self.actor.device)
        # forward
        mu_prime = self.actor.forward(state).to(self.actor.device)
        # clamp
        mu_prime = T.clamp(mu_prime, self.min_action[0], self.max_action[0])
        # return (linear, angular)
        return mu_prime.cpu().detach().numpy()


"""
agent = Agent(model_path="/home/blackstone/Depth_estimation/actor_td3_ep93500")

# for i in range(128):
for i in range(128):
    laser = [1] * 360
    # laser = [np.random.uniform(0.0, 1.0) for _ in range(360)]
    # laser = np.random.uniform(low=0.05, high=1.0, size=(360,)).tolist()
    orientation = [0.0] * 128
    idx = i % 128
    orientation[idx] = 1.0
    distance = [1.0]
    print(orientation)
    input = laser + orientation + distance
    action = agent.get_action(input)
    #cv.imshow("Sim2d", img)
    #cv.waitKey(10)
    linear, angular = action
    print("degree: {}/{} linear: {:.4f} angular: {:.4f}".format(i, 128, linear, angular))
    """


