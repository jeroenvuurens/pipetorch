import torch
import torch.nn as nn

identity=lambda x:x

def flatten_r_image(x):
        return  x[:,0,:,:].view(x.shape[0], -1)

class Perceptron(nn.Module):
    """
    Class that implements a generic MultiLayerPerceptron
    
    Args:
        *with: int
            Sequence of at least two ints, that provide the widths for all the layers in the network.
            The first width should match the number of input features, the last width should match the
            numbetr of target variables (usually 1).
            
        preprocess: func (identity)
            function that will be used on the input first. The default means no preprocessing
            
        inner_activation: func (nn.ReLU())
            activation function that is used on all layers except the output
            
        drop_prob: float (None)
            if provided, Dropout layers are added in between all layers but the last, with a fixed
            dropout probability.
            
        last_activation: func (None)
            the activation function used on the last layer. The most common choices are None for regression
            nn.Sigmoid() for binary classification and nn.Softmax() for multi-label classification.
    """
    
    def __init__(self, *width, preprocess=identity, inner_activation=nn.ReLU(), drop_prob=None, last_activation=None):
        super().__init__()
        self.actions = [preprocess]
        for n, (i, o) in enumerate(zip(width[:-1], width[1:])):
            l = nn.Linear(i, o)
            self.actions.append(l)
            self.__setattr__(f'w{n+1}', l)
            if n < len(width) - 2:
                if drop_prob is not None:
                    self.actions.append(nn.Dropout(p=drop_prob))
                    self.__setattr__(f'drop{n+1}', self.actions[-1])
                self.actions.append(inner_activation)
                self.__setattr__(f'activation{n+1}', self.actions[-1])
            elif last_activation is not None:
                self.actions.append(last_activation)
                self.__setattr__(f'activation{n+1}', self.actions[-1])
        #if width[-1] == 1:
        #    self.reshape = (-1)
        #else:
        #    self.reshape = (-1, width[-1])
        
    def forward(self, x):
        for a in self.actions:
            x = a(x)
        return x #.view(self.reshape)

class ParametricLog(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha), requires_grad=True)

    def forward(self, x):
        # log(1 + α * |x|)
        return torch.log1p(self.alpha * torch.abs(x)) * torch.sign(x)    
    
class Concatenate(nn.Module):
    def __init__(self, *modules, bypass=False):
        super().__init__()
        self.modules_list = nn.ModuleList( modules )
        self.bypass = bypass
        
    def forward(self, X):
        r = [ m(X) for m in self.modules_list ]
        if self.bypass:
            r.append( X )
        return torch.cat( r, dim=1 )
