
import numpy as np
import random
from abc import ABC, abstractmethod

class Jammer(ABC):
    """Abstract base class for jammer behaviors."""
    
    def __init__(self, mesh_twin):
        self.twin = mesh_twin
        self.active = False
        
    @abstractmethod
    def activate(self, **kwargs):
        pass
        
    @abstractmethod
    def step(self):
        """Update jammer state (e.g. move position)."""
        pass
        
    def deactivate(self):
        self.active = False
        self.twin.clear_jammers()


class StaticJammer(Jammer):
    """A jammer that sits at a fixed location."""
    
    def activate(self, position=None, power=20, target_node=None):
        """
        Activate static jammer.
        
        Args:
            position: (x,y) tuple. If None, picks random location from bounds.
            power: dBm power.
            target_node: Optional node to target (will set position to node's loc).
        """
        self.active = True
        
        if target_node is not None:
            position = self.twin.node_positions[target_node]
        elif position is None:
            # Pick random position within graph bounds
            all_pos = list(self.twin.node_positions.values())
            min_x = min(p[0] for p in all_pos)
            max_x = max(p[0] for p in all_pos)
            min_y = min(p[1] for p in all_pos)
            max_y = max(p[1] for p in all_pos)
            
            position = (random.uniform(min_x, max_x), random.uniform(min_y, max_y))
            
        self.position = position
        self.power = power
        
        self.twin.inject_jammer(self.position, self.power, target_node)
        
    def step(self):
        # Static jammer doesn't move
        if self.active:
            # Re-inject to ensure persistence if twin was reset? 
            # (Assuming twin state persists until clear)
            pass


class SweepJammer(Jammer):
    """A jammer that moves across the network area."""
    
    def activate(self, start_pos=None, end_pos=None, speed=1.0, power=20):
        self.active = True
        self.power = power
        self.speed = speed
        
        # Define trajectory
        if start_pos is None:
             # Logic to pick start/end crossing the network
             pass
        
        self.current_pos = start_pos
        self.target_pos = end_pos
        
        self.twin.inject_jammer(self.current_pos, self.power)
        
    def step(self):
        if not self.active:
            return
            
        # Move towards target
        # Update twin with new position
        pass


class RandomJammer(Jammer):
    """A jammer that appears at random locations periodically."""
    pass


class JammerScenarioSimulator:
    """
    Manages the generation of jamming scenarios for training.
    """
    
    def __init__(self, mesh_twin):
        self.twin = mesh_twin
        self.scenarios = {
            'static': StaticJammer(mesh_twin),
            'sweep': SweepJammer(mesh_twin)
        }
        self.current_jammer = None
        
    def inject_scenario(self, scenario_type='static', **params):
        """
        Start a specific jamming scenario.
        
        Args:
            scenario_type (str): 'static', 'sweep', etc.
            **params: Parameters for the jammer (power, duration, etc.)
        """
        if self.current_jammer:
            self.current_jammer.deactivate()
            
        if scenario_type not in self.scenarios:
            print(f"Unknown scenario {scenario_type}, defaulting to static")
            scenario_type = 'static'
            
        self.current_jammer = self.scenarios[scenario_type]
        self.current_jammer.activate(**params)
        
        return self.current_jammer
        
    def step(self):
        """Advance simulation time for dynamic jammers."""
        if self.current_jammer:
            self.current_jammer.step()
            
    def clear(self):
        if self.current_jammer:
            self.current_jammer.deactivate()
            self.current_jammer = None
