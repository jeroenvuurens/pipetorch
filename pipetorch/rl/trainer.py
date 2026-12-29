
import torch
from torch import nn
import inspect
import matplotlib.pyplot as plt
import numpy as np
from torch.optim import AdamW, lr_scheduler
from tqdm.notebook import tqdm

class Trainer:
    """
    DQN Trainer
    
    Args:
        env: Gym environment
        policy: PyTorch module
            That returns the estimated Q values for all actions for a batch of given states
            and also implements a choose_epsilon_greedy( [state], epsilon ) method that is 
            used to explore the environment during training
        replay: Replay buffer that implements:
                get_batch( batch_size ) -> S, A, R, NS, NA, T to get a batch of random training examples
                add( s, a, r, t ) to add a new step at a rondom position in the buffer 
        loss: f( y_pred, y_true) -> float that is used as the training criterium
        batch_size: int (32)
        metric: function( policy ) -> float that is used to compute a validation metric while training
        update_rule: str or function(trainer, gamma, state, action, reward, next_state, next_action, terminal) -> q
            a function that computes the True value of Q according to the 
            Bellman equation for a specific update rule.
            sarsa, q_learning and double_q_learning are currently implemented
        evaluate_interval: int (1000) the validation interval in steps
        target_update_interval: int (1000) after how many steps the target model is set to the policy
        device: torch.device or int or None:
            the device used for training. Set to None on a machine without a GPU, on the server 0-4.
        clip: float (100.0) experimental, clipping can help to prevent numerical overflow
    """
    UPDATE={'q_learning', 'double_q_learning', 'sarsa'}
    
    def __init__(self, 
                 env, 
                 policy, 
                 replay, 
                 loss=nn.MSELoss(), 
                 batch_size=32,
                 update_rule='q_learning',
                 metric=None,
                 validate_interval=1000,
                 target_update_interval=1000,
                 device=2,
                 clip=100.0):
        assert replay is not None, 'Have to pass a replay buffer'
        self.env = env
        if device is None:
            self.device = torch.device('cpu')
        elif type(device) == int:
            self.device = torch.device(f'cuda:{device}')
        else:
            self.device = device
        self.replay = replay.clone()
        self.replay.to(self.device)
        self.loss = loss
        self.policy = policy
        self.policy.to(self.device)
        self.metric = metric
        self.validate_interval = validate_interval
        self.batch_size = batch_size
        self.metrics = []
        self.step = 0
        self.pbar = None
        self.target_update_interval = target_update_interval
        self.clip = clip
        self.update_rule = update_rule
        
    @property
    def target(self):
        try:
            return self._target
        except:
            self._target = self.policy.clone()
            self._target.to( self.device )
            return self._target

    @property
    def update_rule(self):
        return self._update_rule
    
    @update_rule.setter
    def update_rule(self, function):
        if type(function) == str:
            try:
                function = getattr(self, function)
            except:
                raise ValueException(f'update={function} must be an update function in UPDATE')
        assert callable(function), f'{function} must be a function or string that resolves to a function'
        args = inspect.getfullargspec(function).args
        assert len(args) == 8, f'{function} must be a function that accepts 8 arguments: (trainer, gamma, state, action, reward, next_state, next_action, terminal)'
        self._update_rule = function
        
    def plot(self, label, window=5):
        """
        Plot two validation curves, one smoothed and the
        other not
        """
        cumsum = np.cumsum(self.metrics)
        smoothed_metrics = (cumsum[window:] - cumsum[:-window]) / window
        plt.plot(smoothed_metrics, label=label)
        plt.plot(self.metrics[window:], label=label)
        plt.ylabel('survival steps')
        plt.xlabel('training cycles (* step_size)')
        plt.title('Train DQN progress')
                  
    @property
    def optimizer(self):
        try:
            return self._optimizer
        except:
            self._optimizer = AdamW(
                self.policy.parameters(), 
                lr=self.lr, 
                weight_decay=self.weight_decay
            )
            return self._optimizer

    @property
    def scheduler(self):
        try:
            return self._scheduler
        except:
            self._scheduler = lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.max_lr,
                total_steps=self.target_update_interval
            )
            return self._scheduler

    def update_step(self):
        self.step += 1
        if self.pbar:
            self.pbar.update(1)
        if self.metric and (self.step + 1) % (self.validate_interval) == 0:
            self.metrics.append(self.metric(self.policy.choose_greedy))
            if self.verbose:
                print(f'{self.step+1:5d} score {self.metrics[-1]}')
            else:
                self.pbar.set_description(f'Step {self.step+1:5d} score {self.metrics[-1]}')
        if (self.step + 1) % self.target_update_interval == 0:
            self.target.load_state_dict( self.policy.state_dict() )
            try:
                del self._scheduler
            except: pass
        if self.step >= self.end_step:
            self.done = True
            try:
                del self._scheduler
            except: pass
         
    def sarsa(self, gamma, state, action, reward, next_state, next_action, terminal):
        q_next = self.target(next_state).gather(1, next_action)
        y_true = reward + gamma * q_next * (1 - terminal)
        return y_true
        
    def sarsa_seed(self, gamma, state, action, reward, next_state, next_action, terminal):
        q_next = self.policy(next_state).gather(1, next_action)
        y_true = reward + gamma * q_next * (1 - terminal)
        return y_true
        
    def double_q_learning(self, gamma, state, action, reward, next_state, next_action, terminal):
        next_actions = self.policy(next_state).argmax(dim=1, keepdim=True)
        q_next = self.target(next_state).gather(1, next_actions)
        y_true = reward + gamma * q_next * (1 - terminal)
        return y_true
        
    def q_learning(self, gamma, state, action, reward, next_state, next_action, terminal):
        next_actions = self.target(next_state).argmax(dim=1, keepdim=True)
        q_next = self.target(next_state).gather(1, next_actions)
        y_true = reward + gamma * q_next * (1 - terminal)
        return y_true
       
    def q_learning_seed(self, gamma, state, action, reward, next_state, next_action, terminal):
        next_actions = self.policy(next_state).argmax(dim=1, keepdim=True)
        q_next = self.policy(next_state).gather(1, next_actions)
        y_true = reward + gamma * q_next * (1 - terminal)
        return y_true
       
    def _train_batch(self, gamma):
        # Train on a batch
        self.optimizer.zero_grad()
        state_batch, action_batch, reward_batch, next_state_batch, next_action_batch, terminal_batch\
            = self.replay.get_batch( self.batch_size )
        y_pred = self.policy(state_batch).gather(1, action_batch)
        with torch.no_grad():
            y_true = self.update_rule(gamma, 
                                 state_batch, 
                                 action_batch,
                                 reward_batch,
                                 next_state_batch,
                                 next_action_batch,
                                 terminal_batch)
        loss = self.loss( y_pred, y_true )           
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=self.clip)  # Optional stability
        self.optimizer.step()
        self.scheduler.step()
 
    def _train_episode(self, epsilon, gamma):
        """
        Exploit a single episode. At each step, add the
        experience to the replay buffer and train on a 
        batch of random steps.
        
        Args:
            epsilon: float
                probability used to move randomly (explore)
            gamma: float
                discount used to estimate future return
        """
        terminated = truncated = False
        self.replay.new_episode()
        state, info = self.env.reset()
        while not (terminated or truncated or self.done):
            # Not training, just adding experience
            action = self.policy.choose_epsilon_greedy( [state], epsilon=epsilon )
            next_state, reward, terminated, truncated, info = self.env.step(action)
            self.replay.add(state, action, reward, terminated)
            state = next_state
            self.update_step()

            self._train_batch( gamma )
            
    def train(self, 
              steps, 
              lr, 
              epsilon=0.1, 
              gamma=0.99,
              weight_decay=1e-2,
              update_rule=None,
              verbose=False):
        """
        Train for a given number of steps using the given
        hyperparameters.
        
        Args:
            steps: (int)
                Number of time steps to train. If during 
                this the episode terminates, a new episode is 
                started. Can also continue training from a
                previous call.
            lr: (float, float) or float
                Learning rate used in a OneCycleLR scheduler
            epsilon: (float, float) or float (0.1)
                probability used to move randomly (explore)
                is linearly decayed from the upper to the lower bound
            gamma: float (0.99)
                discount used to estimate future return
            weight_decay: float (1e-2)
                weight_decay used in the Adam optimizer
                to regularize the network
            update_rule: see init (None)
                to switch update rules
            verbose: bool (False)
                if True, the evaluation metrics are printed
                during training.
        """
        try:
            del self._scheduler
        except: pass
        try:
            del self._optimizer
        except: pass
        try:
            self.lr, self.max_lr = lr
        except:
            self.lr, self.max_lr = lr, lr
        try:
            eps_low, eps_high = sorted(epsilon)
        except:
            eps_low, eps_high = epsilon, epsilon
        self.weight_decay = weight_decay
        self.verbose = verbose
        self.end_step = self.step + steps
        self.done = False
        self.scheduler
        self.update_rule = update_rule or self.update_rule
        with tqdm(total=steps) as self.pbar:
            while True:
                eps = eps_low + (eps_high - eps_low) * (self.end_step - self.step) / steps
                self._train_episode( eps, gamma )
                if self.done:
                    break
