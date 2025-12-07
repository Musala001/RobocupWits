import numpy as np

def role_assignment(teammate_positions, formation_positions):
    # Input : Locations of all teammate locations and positions
    # Output : Map from unum -> positions
    #-----------------------------------------------------------#

    n = len(teammate_positions)
    
    # Step 1: Create preference lists for players and roles based on Euclidean distance
    player_prefs = {}
    role_prefs = {}
    
    # Calculate preferences for each player (each prefers closer formation positions)
    for i in range(n):
        preferences = []
        for j in range(n):
            # Calculate Euclidean distance between player i and formation position j
            dx = teammate_positions[i][0] - formation_positions[j][0]
            dy = teammate_positions[i][1] - formation_positions[j][1]
            dist = np.sqrt(dx**2 + dy**2)
            preferences.append((dist, j))
        
        # Sort by distance (closest first) and extract role indices
        preferences.sort(key=lambda x: x[0])
        player_prefs[i] = [role_idx for _, role_idx in preferences]
    
    # Calculate preferences for each role (each prefers closer players)
    for j in range(n):
        preferences = []
        for i in range(n):
            # Calculate Euclidean distance between formation position j and player i
            dx = formation_positions[j][0] - teammate_positions[i][0]
            dy = formation_positions[j][1] - teammate_positions[i][1]
            dist = np.sqrt(dx**2 + dy**2)
            preferences.append((dist, i))
        
        # Sort by distance (closest first) and extract player indices
        preferences.sort(key=lambda x: x[0])
        role_prefs[j] = [player_idx for _, player_idx in preferences]
    
    # Step 2: Initialize all players and roles as free
    unmatched_players = list(range(n))
    current_matches = {}  # role -> player match
    next_proposal_index = [0] * n  # Track next preference for each player
    
    # Step 3 & 4: Proposal phase
    while unmatched_players:
        player = unmatched_players[0]
        
        # Check if player has any more roles to propose to
        if next_proposal_index[player] < n:
            # Get the next preferred role for this player
            preferred_role = player_prefs[player][next_proposal_index[player]]
            next_proposal_index[player] += 1
            
            # If the role is free, accept the proposal
            if preferred_role not in current_matches:
                current_matches[preferred_role] = player
                unmatched_players.pop(0)
            else:
                # Role is already matched, check preferences
                current_player = current_matches[preferred_role]
                
                # Get preference ranks
                current_rank = role_prefs[preferred_role].index(current_player)
                new_rank = role_prefs[preferred_role].index(player)
                
                # If new player is preferred (has lower rank), accept new proposal
                if new_rank < current_rank:
                    current_matches[preferred_role] = player
                    unmatched_players.pop(0)
                    unmatched_players.insert(0, current_player)  # Put current player back in unmatched
        else:
            # This player has proposed to all roles (shouldn't happen in stable marriage)
            unmatched_players.pop(0)
    
    # Step 5: Build the final output mapping
    point_preferences = {}
    
    # Convert to the required output format (unum -> formation position)
    # Note: unum is 1-indexed, our player indices are 0-indexed
    for role_idx, player_idx in current_matches.items():
        unum = player_idx + 1  # Convert to 1-indexed unum
        # Ensure we're returning the formation position in the correct format
        point_preferences[unum] = np.array(formation_positions[role_idx])
    
    # Make sure all players 1-5 are assigned (handle edge cases)
    for unum in range(1, 6):
        if unum not in point_preferences:
            # Fallback: assign to formation position based on player index
            player_idx = unum - 1
            if player_idx < len(formation_positions):
                point_preferences[unum] = np.array(formation_positions[player_idx])
            else:
                # Final fallback
                point_preferences[unum] = np.array([0, 0])
    
    return point_preferences