import numpy as np

def GenerateBasicFormation():
    formation = [
        np.array([-13, 0]),    # Goalkeeper
        np.array([-7, -2]),  # Left Defender
        np.array([-0, 3]),   # Right Defender  
        np.array([7, 1]),    # Forward Left
        np.array([12, 0])      # Forward Right
    ]
    return formation

def GenerateDefensiveFormation():
    formation = [
        np.array([-13, 0]),    # Goalkeeper
        np.array([-10, -3]),   # Left defender
        np.array([-10, 0]),    # Center defender
        np.array([-10, 3]),    # Right defender
        np.array([-7, 0])      # Midfielder
    ]
    return formation

def GenerateOffensiveFormation():
    formation = [
        np.array([-13, 0]),    # Goalkeeper
        np.array([-5, -2]),    # Defender
        np.array([0, 0]),      # Midfielder
        np.array([8, -1]),     # Forward left
        np.array([8, 1])       # Forward right
    ]
    return formation

def GenerateKickoffFormation():
    formation = [
        np.array([-13, 0]),    # Player 1: Goalkeeper
        np.array([-7, -2]),    # Player 2: Left
        np.array([-0, 3]),     # Player 3: Center
        np.array([-1, 0]),     # Player 4: Kickoff taker
        np.array([-7, 2])      # Player 5: Right
    ]
    return formation