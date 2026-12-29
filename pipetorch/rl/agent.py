
from abc import ABC, abstractmethod
import numpy as np

class Agent(ABC):
    """
    """
    def __init__(self, action_space, state_shape):
        self.action_space = action_space
        self.state_shape = state_shape
    
    @classmethod
    def from_env(cls, env):
        return cls( env.action_space, env.observation_space.shape )
    
    def __call__(self, state):
        if len(state.shape()) == len(self.state_shape) + 1:
            return self.value_array( state )
        elif len(state.shape()) == len(self.state_shape):
            return self.value( state )
            
    def value(self, state):
        return self.value_array( [ state ] )
    
    def value_array(self, states):
        return [ self.value(s) for s in states ]
        
class Random(Agent):
    # @classmethod
    # def from_env(cls, env):
    #     return cls( env.action_space, env.observation_space.shape )
    
    def value_array(self, state):
        return np.random.random((1, len(self.action_space)))
  
    
