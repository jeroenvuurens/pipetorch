
import numpy as np
from abc import ABC, abstractmethod
import gymnasium as gym
import random

class Env(ABC):
    """
    A wrapper class for Gym that can play and record an episode with a 
    given agent. 
    """
    def __init__(self, 
                 env, 
                 state_label=[],
                 map_action=None,
                 fixed=None, 
                 modify_reward=None, 
                 **kwargs):
        self.state_label = state_label
        self.env = env
        self.envkwargs = kwargs
        self._fixed = fixed
        self.modify_reward = modify_reward
        self.map_action = map_action
        if map_action is not None:
            self.action_space = gym.spaces.Discrete(len(map_action))
    
    def fixed(self):
        state, _ = self.reset()
        return self.__class__(fixed = state.copy(), 
                              modify_reward = self.modify_reward,
                              **self.envkwargs)
    
    @property
    def state_index(self):
        try:
            return self._state_index
        except:
            self._state_index = { label:i for i, label in enumerate( self.state_label ) }
            return self._state_index
    
    @property
    def unwrapped(self):
        """
        The original CartPole environment, 
        to allow to set a specific starting position.
        """
        def unwrap_env(env):
            try:
                return unwrap_env(env.env)
            except:
                return env
        try:
            return self._orig_env
        except:
            self._orig_env = unwrap_env(self)
            return self._orig_env
    
    def value_interval(self, value):
        if type(value) == list:
            return (value[1] - value[0]) * random.random() + value[0]
        else:
            return value
        
    def set_state(self, key, value):
        self.unwrapped.state[ self.state_index[key] ] = value
        
    def modify_action(self, action):
        return self.map_action[action]
    
    def reset(self):
        """
        reset the environment. By initializing with pos, 
        speed angle and pole_speed, 
        you can reset to a specific setting to 
        reproduce results.
        """
        self.env.reset()
        if self._fixed is not None:
            self.unwrapped.state = self._fixed.copy()
        else:
            for key, value in self.envkwargs.items():
                if value is not None:
                    self.set_state( key, self.value_interval(value) )
        self.done = False
        self.current_state = np.array(self.unwrapped.state, dtype=np.float32)
        return self.current_state, {}
    
    def step(self, action):
        if self.map_action:
            action = self.modify_action(action)
        state, reward, terminated, truncated, info = self.env.step(action)
        if callable(self.modify_reward):
            reward = self.modify_reward( state, reward, terminated ) 
        self.done = terminated or truncated
        self.current_state = state
        return state, reward, terminated, truncated, info
    
    def close(self):
        return self.env.close()
      
    def render(self):
        return self.env.render()
        
    def generate(self, agent):
        """
        Returns a generator that uses an agent(X)->Q
        to greedily play the game.
        
        Yields state, action, reward, terminated
        """
        state, _ = self.reset()
        while True:
            action = np.argmax(agent([state]), axis=1)[0]
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            yield state, action, reward, terminated
            if terminated or truncated:
                break
            state = next_state
       
    @property
    def action_space(self):
        try:
            return self._action_space
        except:
            self._action_space = self.env.action_space
            return self._action_space
        
    @action_space.setter
    def action_space(self, value):
        self._action_space = value
        
    @property
    def observation_space(self):
        return self.env.observation_space
        
    def map_action(self, action):
        return action
        
    def play(self, agent, epsilon=0.0, animate=False, delay=0):
        """
        Play an episode with the given agent. 
        
        The agent should return Q values for any given (*state, action), which
        is used in an epsilon-greedy policy. The episode is recorded
        so that agents can be trained.
        
        Args:
            agent: callable(*state, action) -> Q value
            epsilon: float (0.0) for epsilon-greedy exploration
            animate: bool (False) if True the environment is rendered in a widget
            delay: float (0) delay between frames to slow down the animation
            
        Returns:
            episode: [(*state, action, reward)]
        """
        with Widget( self.env, show=animate, delay=delay) as widget:
            self.reset()
            widget.animate()
            while not self.done:
                Q = agent( torch.tensor([ self.current_state]) )
                self.Q = Q
                action = np.argmax( Q, axis=1 )[0]
                self.step(action)
                widget.animate()
            return self.episode
 

class MountainCar(Env):
    """
    A wrapper class for Gym CartPole that can play and record an episode with a 
    given agent. 
    """    
    def __init__(self, pos=None, speed=None, **kwargs):
        env = gym.make("MountainCar-v0", 
                            render_mode="rgb_array", 
                            max_episode_steps=500)
        super().__init__(env=env, 
                         state_label=['pos', 'speed'],
                         map_action=[0,2],
                         pos=pos, 
                         speed=speed,
                         **kwargs)

class CartPole:
    """
    A wrapper class for Gym CartPole that can play and record an episode with a 
    given agent. 
    """
    def __init__(self, pos=None, speed=None, angle=None, pole_speed=None, **kwargs):
        env = gym.make("CartPole-v1", 
                        render_mode="rgb_array", 
                        max_episode_steps=2000)
        super().__init__(env=env, 
                         state_label=['pos', 'speed', 'angle', 'pole_speed'], 
                         pos=pos, 
                         speed=speed, 
                         angle=angle,
                         pole_speed=pole_speed,
                         **kwargs)
