
from abc import ABC, abstractmethod
import torch
from torch import nn
import numpy as np

class Policy(nn.Module, ABC):
    """
    """
    def __init__(self, action_space, **kwargs):
        super().__init__(**kwargs)
        
    def to(self, device):
        """
        Move the model to the given device
        """
        super().to(device)
        self.device = device

    @abstractmethod
    def random_action(self):
        ...
        
    def predict(self, state):
        with torch.no_grad():
            state = torch.tensor( np.array(state) ).to(self.device)
            return self(state)
        
    def choose_greedy(self, state):
        return torch.argmax( self.predict(state), dim=1 )[0].item()
    
    def choose_epsilon_greedy(self, state, epsilon=0.0):
        if np.random.random() < epsilon:
            return self.random_action()
        with torch.no_grad():
            return self.choose_greedy(state)

class TwoLayerPerceptron(Policy):
    """
    A PytTorch 2-layer Perceptron, to estimate Q values
    for a given state.
    
    Args:
        state_space: int
            size of the input layer, which should be the 
            same as the dimensionality of the state.
        hidden: int
            size of the hidden layer
        action_space: int
            size of the ouput layer, which should be the
            same as the number of possible actions. The network
            will simultaneously predict all Q values for a
            given state.
    """
    def __init__(self, in_size, hidden, out_size):
        super().__init__(out_size)
        self.in_size = in_size
        self.hidden = hidden
        self.out_size = out_size
        self.w1 = nn.Linear(in_size, hidden)
        self.w2 = nn.Linear(hidden, out_size)
        self.relu = nn.ReLU()
        
    @classmethod
    def from_env(cls, env, hidden):
        return cls(env.observation_space.shape[0], hidden, env.action_space.n)
        
    def random_action(self):
        return np.random.randint(0, self.out_size)
        
    def forward(self, state):
        h = self.relu(self.w1(state))
        y = self.w2( h )
        return y
    
    def clone(self):
        """
        Returns: a clone of the model, which is useful 
        for creating a target network.
        """
        r = self.__class__(self.in_size,
                           self.hidden, 
                           self.out_size)
        r.load_state_dict( self.state_dict() )
        return r
