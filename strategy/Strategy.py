import math
import numpy as np
from math_ops.Math_Ops import Math_Ops as M

class Strategy():
    def __init__(self, world):
        self.world = world  # Store world reference
        self.play_mode = world.play_mode
        self.robot_model = world.robot  
        self.my_head_pos_2d = self.robot_model.loc_head_position[:2]
        self.player_unum = self.robot_model.unum
        self.mypos = (world.teammates[self.player_unum-1].state_abs_pos[0],world.teammates[self.player_unum-1].state_abs_pos[1])
       
        self.side = 1 if world.team_side_is_left else 0

        self.teammate_positions = [teammate.state_abs_pos[:2] if teammate.state_abs_pos is not None 
                                    else None for teammate in world.teammates]
        
        self.opponent_positions = [opponent.state_abs_pos[:2] if opponent.state_abs_pos is not None 
                                    else None for opponent in world.opponents]

        self.my_ori = self.robot_model.imu_torso_orientation
        self.ball_2d = world.ball_abs_pos[:2]
        self.ball_vec = self.ball_2d - self.my_head_pos_2d
        self.ball_dir = M.vector_angle(self.ball_vec)
        self.ball_dist = np.linalg.norm(self.ball_vec)
        self.ball_sq_dist = self.ball_dist * self.ball_dist
        self.ball_speed = np.linalg.norm(world.get_ball_abs_vel(6)[:2])

        self.PM_GROUP = world.play_mode_group
        self.slow_ball_pos = world.get_predicted_ball_pos(0.5)

        # Calculate distances to ball
        self.teammates_ball_sq_dist = []
        for p in world.teammates:
            if p.state_abs_pos is not None and not p.state_fallen:
                dist = np.sum((p.state_abs_pos[:2] - self.slow_ball_pos) ** 2)
                self.teammates_ball_sq_dist.append(dist)
            else:
                self.teammates_ball_sq_dist.append(1000)

        self.opponents_ball_sq_dist = []
        for p in world.opponents:
            if p.state_abs_pos is not None and not p.state_fallen:
                dist = np.sum((p.state_abs_pos[:2] - self.slow_ball_pos) ** 2)
                self.opponents_ball_sq_dist.append(dist)
            else:
                self.opponents_ball_sq_dist.append(1000)

        self.min_teammate_ball_sq_dist = min(self.teammates_ball_sq_dist)
        self.min_teammate_ball_dist = math.sqrt(self.min_teammate_ball_sq_dist)
        self.min_opponent_ball_sq_dist = min(self.opponents_ball_sq_dist)
        self.min_opponent_ball_dist = math.sqrt(self.min_opponent_ball_sq_dist)
        self.active_player_unum = self.teammates_ball_sq_dist.index(self.min_teammate_ball_sq_dist) + 1

        # Game state tracking
        self.last_ball_owner = None
        self.attack_phase = 0

    def IsOurSetPiece(self):
        """Check if it's our set piece"""
        our_modes = [
            self.world.M_OUR_KICKOFF, self.world.M_OUR_FREE_KICK, self.world.M_OUR_CORNER_KICK,
            self.world.M_OUR_GOAL_KICK, self.world.M_OUR_KICK_IN
        ]
        return self.play_mode in our_modes

    def IsTheirSetPiece(self):
        """Check if it's opponent's set piece"""
        their_modes = [
            self.world.M_THEIR_KICKOFF, self.world.M_THEIR_FREE_KICK, self.world.M_THEIR_CORNER_KICK,
            self.world.M_THEIR_GOAL_KICK, self.world.M_THEIR_KICK_IN
        ]
        return self.play_mode in their_modes

    def IsKickoff(self):
        return self.play_mode == self.world.M_OUR_KICKOFF

    def ShouldShoot(self):
        """Optimal shooting conditions - since no goalkeeper, shoot from anywhere"""
        if self.ball_dist > 1.2:
            return False
            
        # SHOOT FROM ANYWHERE IN OPPONENT HALF
        if self.mypos[0] > 0:
            return True
            
        # SHOOT FROM OUR HALF IF WE HAVE CLEAR PATH
        if self.mypos[0] > -5 and abs(self.mypos[1]) < 3:
            return True
            
        return False

    def GetShootTarget(self):
        """Since no goalkeeper, shoot straight at goal"""
        return np.array([15, 0])

    def GetBestPassReceiver(self):
        """Find optimal pass receiver"""
        best_receiver = None
        best_score = -9999
        
        for i in range(1, 6):
            if i == self.player_unum:
                continue
                
            teammate_pos = self.teammate_positions[i-1]
            if teammate_pos is None:
                continue
                
            score = 0
            
            # Prefer forward passes
            if teammate_pos[0] > self.mypos[0]:
                score += 100
            else:
                continue  # No backward passes in attack
                
            # Bonus for being close to opponent goal
            score += teammate_pos[0] * 5
            
            # Bonus for being open
            min_opp_dist = 10
            for opp_pos in self.opponent_positions:
                if opp_pos is not None:
                    dist = np.linalg.norm(teammate_pos - opp_pos)
                    min_opp_dist = min(min_opp_dist, dist)
            score += min_opp_dist * 3
            
            # Small penalty for very long passes
            pass_dist = np.linalg.norm(teammate_pos - self.mypos)
            score -= pass_dist * 0.2
            
            if score > best_score:
                best_score = score
                best_receiver = i
                
        return best_receiver

    def ShouldIChaseBall(self):
        """Smart ball chasing - only closest player unless ball is free"""
        if self.player_unum == self.active_player_unum:
            return True
            
        # If ball is in opponent half and relatively free, go for it
        if self.ball_2d[0] > 0 and self.ball_dist < 4.0 and self.min_teammate_ball_dist > 2.0:
            return True
            
        return False

    def GetFormationPosition(self):
        """Optimal formation based on game state"""
        ball_x = self.ball_2d[0]
        
        if self.IsTheirSetPiece():
            # Defensive formation during opponent set pieces
            return self.GetDefensivePosition()
        elif ball_x < -5:
            # Defensive formation in our half
            return self.GetDefensivePosition()
        elif ball_x > 5:
            # Attacking formation in opponent half
            return self.GetAttackingPosition()
        else:
            # Balanced formation in midfield
            return self.GetBalancedPosition()

    def GetDefensivePosition(self):
        """Defensive formation positions"""
        positions = {
            1: np.array([-13, 0]),    # Goalkeeper
            2: np.array([-10, -3]),   # Left defender
            3: np.array([-10, 0]),    # Center defender
            4: np.array([-10, 3]),    # Right defender
            5: np.array([-7, 0])      # Defensive midfielder
        }
        return positions.get(self.player_unum, np.array([-5, 0]))

    def GetAttackingPosition(self):
        """Attacking formation positions"""
        positions = {
            1: np.array([-13, 0]),    # Goalkeeper
            2: np.array([-5, -4]),    # Left wing
            3: np.array([8, 0]),      # Central striker
            4: np.array([-5, 4]),     # Right wing
            5: np.array([5, 0])       # Attacking midfielder
        }
        return positions.get(self.player_unum, np.array([0, 0]))

    def GetBalancedPosition(self):
        """Balanced formation positions"""
        positions = {
            1: np.array([-13, 0]),    # Goalkeeper
            2: np.array([-8, -3]),    # Left midfielder
            3: np.array([-3, 0]),     # Center midfielder
            4: np.array([-8, 3]),     # Right midfielder
            5: np.array([2, 0])       # Forward
        }
        return positions.get(self.player_unum, np.array([-5, 0]))

    def GetKickoffPosition(self):
        """Kickoff formation - optimized for quick attack"""
        positions = {
            1: np.array([-13, 0]),    # Goalkeeper
            2: np.array([-8, -3]),    # Left
            3: np.array([-1, 0]),     # Center (receiver)
            4: np.array([-8, 3]),     # Right
            5: np.array([-0.5, 0])    # Kickoff taker
        }
        return positions.get(self.player_unum, np.array([-5, 0]))

    def GetCornerKickPosition(self):
        """Positions for corner kicks"""
        if self.player_unum == 1:
            return np.array([-13, 0])
        elif self.player_unum in [2, 3, 4, 5]:
            # All outfield players in attacking positions
            return np.array([10, 0])
        return np.array([8, 0])

    def GetFreeKickPosition(self):
        """Positions for free kicks"""
        if self.player_unum == self.active_player_unum:
            # Free kick taker stays near ball
            return self.ball_2d + np.array([-1, 0])
        else:
            # Others get in attacking positions
            return self.GetAttackingPosition()

    def IsBallInShootingRange(self):
        """Check if ball is in good shooting position"""
        return self.ball_2d[0] > 8 and abs(self.ball_2d[1]) < 5

    def GetOptimalShotTarget(self):
        return np.array([15, -0.8])  # Bottom corner
    