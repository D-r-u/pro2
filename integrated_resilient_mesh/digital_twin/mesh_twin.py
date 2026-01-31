
import networkx as nx
import numpy as np
import sys
import os

# Add local paths to sys.path to access sibling modules
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from ..config import *

# Try importing Digital Twin modules with better path resolution
try:
    # Get the research directory (parent of integrated_resilient_mesh)
    research_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    dt_dir = os.path.join(research_dir, "dt-radio-environment-novel-approach")
    
    if dt_dir not in sys.path:
        sys.path.insert(0, dt_dir)
    
    # Now try importing
    from src.utils.radiomap_utils import RadioMap, Transmitter
    from src.utils.pl_utils import PathLossMapCollection
    
    print(f"[SUCCESS] Imported Digital Twin modules from: {dt_dir}")
    DT_AVAILABLE = True
    
except ImportError as e:
    print(f"[WARNING] Could not import Digital Twin modules: {e}")
    print(f"  Attempted path: {dt_dir if 'dt_dir' in locals() else 'unknown'}")
    print("  Using mock implementations instead.")
    DT_AVAILABLE = False
    
    # Mock classes if actual code isn't available
    class RadioMap:
        def __init__(self, *args, **kwargs): pass
        def add_transmitter(self, *args, **kwargs): pass
    
    class Transmitter:
        def __init__(self, *args, **kwargs): pass
    
    class PathLossMapCollection:
        def __init__(self, *args, **kwargs): pass


class MeshNetworkTwin:
    """
    Digital Twin of the Wireless Mesh Network.
    
    This class bridges the gap between the NetworkX graph representation used by 
    the RL agents (RP15) and the Radio Map representation used by the 
    anomaly detection system (Digital Twin).
    """
    
    def __init__(self, graph, radio_map_config=None, pathloss_map=None):
        """
        Initialize the Digital Twin.
        
        Args:
            graph (nx.Graph): The networkx graph representing the mesh topology
            radio_map_config (dict): Configuration for the radio map generation
            pathloss_map (PathLossMapCollection): Pre-computed path loss maps
        """
        self.graph = graph.copy()
        self.config = radio_map_config or {}
        
        # Map graph nodes to physical positions
        self.node_positions = nx.get_node_attributes(graph, 'pos')
        if not self.node_positions:
            # Generate random positions if none exist
            pos = nx.spring_layout(graph)
            self.node_positions = {n: (p[0]*100, p[1]*100) for n, p in pos.items()}
            nx.set_node_attributes(self.graph, self.node_positions, 'pos')
            
        self.pathloss_map = pathloss_map
        self.active_jammers = []
        self.current_radio_map = None
        
        # Initialize the base radio map
        self._init_radio_map()
        
    def _init_radio_map(self):
        """Initialize the radio map based on current node positions."""
        scene_size = self.config.get('scene_size', (100, 100))
        resolution = self.config.get('resolution', 1.0)
        
        self.current_radio_map = RadioMap(scene_size, resolution)
        
        # Add legitimate nodes as transmitters
        tx_power = self.config.get('tx_power', 20)  # dBm
        
        for node_id, pos in self.node_positions.items():
            # In a real implementation, we would map each node to a specific 
            # path loss map based on its position. For now, we use a simplified model
            # or select the closest available path loss map
            
            # Placeholder for path loss linkage
            pl_map = None 
            if self.pathloss_map:
                # logic to find appropriate pl_map
                pass
                
            # self.current_radio_map.add_transmitter('tx', pos, tx_power, pl_map)

    def inject_jammer(self, position, power, target_node=None):
        """
        Inject a simulated jammer into the environment.
        
        Args:
            position (tuple): (x, y) coordinates of the jammer
            power (float): Jamming power in dBm
            target_node (int, optional): Node ID to target specifically
            
        Returns:
            dict: Details of the injected jammer
        """
        if target_node is not None:
            if target_node in self.node_positions:
                position = self.node_positions[target_node]
                print(f"Targeting node {target_node} at {position}")
                
        print(f"Injecting jammer at {position} with power {power}dBm")
        
        jammer_info = {
            'pos': position,
            'power': power,
            'target': target_node
        }
        
        self.active_jammers.append(jammer_info)
        
        # Update radio map to reflect jamming
        # self.current_radio_map.add_transmitter('jammer', position, power, pl_map)
        
        return jammer_info
        
    def clear_jammers(self):
        """Remove all active jammers."""
        self.active_jammers = []
        self._init_radio_map()  # Reset to clean state
        
    def get_interference(self, node_id):
        """Calculate total interference power at a node from all active jammers."""
        if node_id not in self.node_positions:
            return 0.0
            
        pos = np.array(self.node_positions[node_id])
        total_interference = -100.0 # Start at noise floor (dBm)
        
        for jammer in self.active_jammers:
            j_pos = np.array(jammer['pos'])
            dist = np.linalg.norm(pos - j_pos)
            # Interference = Power - 20*log10(dist) - simplified path loss
            # Convert dBm to linear for summation if needed, but here we'll 
            # just take the max or use a simplified sum
            interference = (
                jammer['power'] 
                - 20 * np.log10(max(dist, 1)) 
                - 60  # path loss offset for realistic range
            )
            total_interference = max(total_interference, interference)
            
        return total_interference

    def get_link_pdr(self, u, v):
        """
        Calculate Packet Delivery Rate for a link based on interference.
        PDR = exp(-k * interference_linear) or simplified threshold model.
        """
        int_u = self.get_interference(u)
        int_v = self.get_interference(v)
        max_int = max(int_u, int_v)
        
        # Simple SIGMOID model for PDR
        # If max_int is -100dBm (noise floor), PDR = 1.0
        # If max_int is -40dBm (heavy jamming), PDR = 0.0
        # Center at -70dBm
        k = 0.15
        pdr = 1.0 / (1.0 + np.exp(k * (max_int + 70)))
        return float(pdr)

    def get_affected_links(self, threshold_dbm=-70):
        """Identify links where interference exceeds threshold."""
        affected_edges = []
        for u, v in self.graph.edges():
            int_u = self.get_interference(u)
            int_v = self.get_interference(v)
            if int_u > threshold_dbm or int_v > threshold_dbm:
                affected_edges.append((u, v))
        return affected_edges

    def get_node_observations(self):
        """
        Get simulated RSAa measurements for all nodes.
        Used for anomaly detection.
        """
        observations = {}
        for node_id, pos in self.node_positions.items():
            # In full impl, get value from self.current_radio_map at pos
            # For now, return mock values modified by jammers
            val = -50.0 # Nominal RSS
            
            for jammer in self.active_jammers:
                dist = np.linalg.norm(np.array(pos) - np.array(jammer['pos']))
                interference = jammer['power'] - 20 * np.log10(max(dist, 1))
                val += interference # Add interference
                
            observations[node_id] = val
        return observations
