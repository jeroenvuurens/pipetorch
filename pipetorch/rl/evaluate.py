
class EvaluateSteps:
    def __init__(self, env, validation_size):
        self.validation_set = [ env.fixed() for i in range(validation_size) ]
    
    def reset(self):
        self.metric = 0
    
    def update(self, state, reward, terminated, truncated):
        self.metric += 1
    
    def finish(self):
        return self.metric / len(self.validation_set)
    
    def __call__(self, policy):
        self.reset()
        for env in self.validation_set:
            state, _ = env.reset()
            while True:
                action = policy( [ state ] )
                state, reward, terminated, truncated, _ = env.step( action )
                self.update( state, reward, terminated, truncated )
                if terminated or truncated:
                    break
        return self.finish()
