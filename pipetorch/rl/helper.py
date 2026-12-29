
from IPython.display import clear_output
import ipywidgets as widgets
from IPython import display
from time import sleep
import cv2

class Widget:
    """
    Context Manager to render an environment in a widget
    
    Params:
        env: Gym.Env, the env to render
        show: bool (True), whether the environment is rendered
        delay: float (0.0), a delay between steps
    """
    def __init__(self, env, delay=0, show=True):
        self.show = show
        self.env = env
        self.delay = delay

    def __enter__(self):
        if self.show:
            self.widget = widgets.Image(format='jpeg')
            display.display(self.widget)
        return self

    def animate(self):
        if self.show:
            frame = cv2.cvtColor(self.env.render(), cv2.COLOR_RGB2BGR)
            _, jpeg = cv2.imencode('.jpeg', frame)
            self.widget.value = jpeg.tobytes()
            sleep(self.delay)  
            
    def __exit__(self, *args):
        pass
