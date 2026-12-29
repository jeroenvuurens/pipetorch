
import torch
import numpy as np

class Replay:
    """
    Replay buffer that can be used to cache steps from 
    episodes and generate random batches for training
    a NN.
    
    Args:
        memory_size: int (50000)
            number of steps that is cached
        batch_size: int (32)
            number of data points (steps) per batch
        device: torch.device (cpu)
            the device used to store the buffer
    """
    def __init__(self, memory_size=50000):
        self.memory_size = memory_size
        self.unseeded = True
        self.device = torch.device('cpu')
    
    @classmethod
    def burn(cls, env, agent, memory_size=50000):
        """
        Create a replay buffer and seed the buffer with 
        episodes generated using the given agent.
        """
        r = cls(memory_size)
        r.last_index = -1
        while not r.filled():
            r.new_episode()
            for state, action, reward, terminated in env.generate(agent):
                r.fill(state, action, reward, terminated)
                if r.filled():
                    break
        return r

    def to(self, device):
        """
        Transfer the replay buffer to the given device
        """
        if device != self.device:
            self.state = self.state.to(device)
            self.action = self.action.to(device)
            self.reward = self.reward.to(device)
            self.next_state = self.next_state.to(device)
            self.next_action = self.next_action.to(device)
            self.terminal = self.terminal.to(device)
            self.device = device
        
    def clone(self):
        """
        Return a clone of the Replay buffer, which is more
        efficiently than burning a new buffer every time
        """
        r = Replay(self.memory_size)
        r.unseeded = self.unseeded
        r.state = self.state.clone()
        r.action = self.action.clone()
        r.reward = self.reward.clone()
        r.next_state = self.next_state.clone()
        r.next_action = self.next_action.clone()
        r.terminal = self.terminal.clone()
        r.last_index = self.last_index
        r.device = self.device
        return r
    
    def randi(self):
        return np.random.randint(low=0, high=self.memory_size)
    
    def seed(self, state):
        self.state = torch.zeros((self.memory_size, *state.size()), dtype=torch.float32, device=self.device)
        self.action = torch.zeros((self.memory_size, 1), dtype=torch.long, device=self.device)
        self.reward = torch.zeros((self.memory_size, 1), dtype=torch.float32, device=self.device)
        self.next_state = torch.zeros((self.memory_size, *state.size()), dtype=torch.float32, device=self.device)
        self.next_action = torch.zeros((self.memory_size, 1), dtype=torch.long, device=self.device)
        self.terminal = torch.zeros((self.memory_size, 1), dtype=torch.float32, device=self.device)
        self.last_index = -1
        
    def new_episode(self):
        self.current_state = None
    
    def _set(self, i, next_state, next_action, next_reward):
        next_state = torch.tensor(next_state, dtype=torch.float32, device=self.device)
        next_action = torch.tensor(next_action, dtype=torch.long, device=self.device).unsqueeze(0)
        next_reward = torch.tensor(next_reward, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.current_state is not None:
            self.state[i] = self.current_state
            self.action[i] = self.current_action
            self.reward[i] = self.current_reward
            self.next_state[i] = next_state
            self.next_action[i] = next_action
            self.terminal[i] = torch.zeros((1,), dtype=torch.float32, device=self.device)
            self.last_index = i
        elif self.unseeded:
            self.unseeded = False
            self.seed( next_state )
        self.current_state = next_state
        self.current_action = next_action
        self.current_reward = next_reward
    
    def add(self, state, action, reward, terminated):
        """
        Add a time step from a generated episode to 
        a random location in the buffer. If the step
        is a terminal state, this step is marked to have
        no next_state.
        """
        self._set( self.randi(), state, action, reward )
        if terminated:
            self._add_terminal()
    
    def fill(self, state, action, reward, terminated):
        """
        Used by burn() to consecutively fill the buffer
        """
        self._set( self.last_index+1, state, action, reward )
        if terminated and not self.filled():
            self._fill_terminal()
 
    def _set_terminal(self, i):
        self.state[i] = self.current_state
        self.action[i] = self.current_action
        self.reward[i] = self.current_reward
        self.terminal[i] = torch.ones((1,), dtype=torch.float32, device=self.device)
        self.last_index = i
    
    def _add_terminal(self):
        self._set_terminal( self.randi() )
    
    def _fill_terminal(self):
        self._set_terminal( self.last_index + 1 )

    def filled(self):
        return self.last_index == self.memory_size - 1
            
    def get_batch(self, batch_size):
        """
        Returns: A random selection of S, A, R, S', A', T
        from the buffer. The selection is size batch_size.
        The data is returned in 6 2D PyTorch Tensors, ready
        to use for training.
        """
        choice = torch.randint(low=0, high=self.memory_size, size=(batch_size,))
        r = [self.state[choice],
            self.action[choice],
            self.reward[choice],
            self.next_state[choice],
            self.next_action[choice],
            self.terminal[choice]]
        return r
