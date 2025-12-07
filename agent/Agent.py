from agent.Base_Agent import Base_Agent
from math_ops.Math_Ops import Math_Ops as M
import numpy as np

from strategy.Strategy import Strategy 

class Agent(Base_Agent):
    def __init__(self, host:str, agent_port:int, monitor_port:int, unum:int,
                 team_name:str, enable_log, enable_draw, wait_for_server=True, is_fat_proxy=False) -> None:
        
        robot_type = (0,1,1,1,2,3,3,3,4,4,4)[unum-1]
        super().__init__(host, agent_port, monitor_port, unum, robot_type, team_name, enable_log, enable_draw, True, wait_for_server, None)

        self.enable_draw = enable_draw
        self.state = 0
        self.kick_direction = 0
        self.kick_distance = 0
        self.fat_proxy_cmd = "" if is_fat_proxy else None
        self.fat_proxy_walk = np.zeros(3)

        self.init_pos = ([-14,0],[-9,-5],[-9,0],[-9,5],[-5,-5],[-5,0],[-5,5],[-1,-6],[-1,-2.5],[-1,2.5],[-1,6])[unum-1]
        self.kickoff_completed = False
        self.set_piece_completed = False
        self.attack_build_up = False

    def beam(self, avoid_center_circle=False):
        r = self.world.robot
        pos = self.init_pos[:]
        self.state = 0

        if avoid_center_circle and np.linalg.norm(self.init_pos) < 2.5:
            pos[0] = -2.3 

        if np.linalg.norm(pos - r.loc_head_position[:2]) > 0.1 or self.behavior.is_ready("Get_Up"):
            self.scom.commit_beam(pos, M.vector_angle((-pos[0],-pos[1])))
        else:
            if self.fat_proxy_cmd is None:
                self.behavior.execute("Zero_Bent_Knees_Auto_Head")
            else:
                self.fat_proxy_cmd += "(proxy dash 0 0 0)"
                self.fat_proxy_walk = np.zeros(3)

    def move(self, target_2d=(0,0), orientation=None, is_orientation_absolute=True,
             avoid_obstacles=True, priority_unums=[], is_aggressive=False, timeout=3000):
        r = self.world.robot

        if self.fat_proxy_cmd is not None:
            self.fat_proxy_move(target_2d, orientation, is_orientation_absolute)
            return

        if avoid_obstacles:
            target_2d, _, distance_to_final_target = self.path_manager.get_path_to_target(
                target_2d, priority_unums=priority_unums, is_aggressive=is_aggressive, timeout=timeout)
        else:
            distance_to_final_target = np.linalg.norm(target_2d - r.loc_head_position[:2])

        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target)

    def kickTarget(self, strategyData, mypos_2d=(0,0),target_2d=(0,0), abort=False, enable_pass_command=False):
        vector_to_target = np.array(target_2d) - np.array(mypos_2d)
        kick_distance = np.linalg.norm(vector_to_target)
        direction_radians = np.arctan2(vector_to_target[1], vector_to_target[0])
        kick_direction = np.degrees(direction_radians)

        if hasattr(strategyData, 'min_opponent_ball_dist') and strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = kick_direction
        self.kick_distance = kick_distance

        if self.fat_proxy_cmd is None:
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort)
        else:
            return self.fat_proxy_kick()

    def think_and_send(self):
        behavior = self.behavior
        strategyData = Strategy(self.world)
        d = self.world.draw

        if strategyData.play_mode == self.world.M_GAME_OVER:
            pass
        elif strategyData.PM_GROUP == self.world.MG_ACTIVE_BEAM:
            self.beam()
            self.kickoff_completed = False
            self.set_piece_completed = False
            self.attack_build_up = False
        elif strategyData.PM_GROUP == self.world.MG_PASSIVE_BEAM:
            self.beam(True)
            self.kickoff_completed = False
            self.set_piece_completed = False
            self.attack_build_up = False
        elif self.state == 1 or (behavior.is_ready("Get_Up") and self.fat_proxy_cmd is None):
            self.state = 0 if behavior.execute("Get_Up") else 1
        else:
            if strategyData.play_mode != self.world.M_BEFORE_KICKOFF:
                self.select_skill(strategyData)
            else:
                pass

        self.radio.broadcast()

        if self.fat_proxy_cmd is None:
            self.scom.commit_and_send( strategyData.robot_model.get_command() )
        else:
            self.scom.commit_and_send( self.fat_proxy_cmd.encode() ) 
            self.fat_proxy_cmd = ""

    def select_skill(self, strategyData):
        drawer = self.world.draw
        
        # Handle different game situations
        if strategyData.IsKickoff() and not self.kickoff_completed:
            return self.HandleKickoff(strategyData)
        elif strategyData.play_mode == self.world.M_OUR_CORNER_KICK:
            return self.HandleCornerKick(strategyData)
        elif strategyData.play_mode in [self.world.M_OUR_FREE_KICK, self.world.M_OUR_GOAL_KICK]:
            return self.HandleFreeKick(strategyData)
        elif strategyData.IsTheirSetPiece():
            return self.HandleOpponentSetPiece(strategyData)
        else:
            # Normal play
            self.kickoff_completed = True
            self.set_piece_completed = False
            return self.HandleNormalPlay(strategyData)

    def HandleKickoff(self, strategyData):
        """Kickoff taker (always 5) passes to player 3."""
        drawer = self.world.draw

        if strategyData.player_unum == 5:
            drawer.annotation((0, 10.5), "KICKOFF: 5 -> 3", drawer.Color.yellow, "status")

            if strategyData.ball_dist < 0.7:
                # Target is player 3
                if strategyData.teammate_positions[2] is not None:
                    target_pos = np.array(strategyData.teammate_positions[2])
                else:
                    # fallback to nearest teammate
                    target_pos = None
                    min_d = 1e9
                    for i, pos in enumerate(strategyData.teammate_positions):
                        if pos is None:
                            continue
                        unum = i + 1
                        if unum == strategyData.player_unum:
                            continue
                        d = np.linalg.norm(np.array(pos) - strategyData.mypos)
                        if d < min_d:
                            min_d = d
                            target_pos = np.array(pos)
                    if target_pos is None:
                        target_pos = np.array([-5.0, 0.0])

                drawer.annotation((0, 9.5), f"Kickoff pass to 3 -> {target_pos}", drawer.Color.green, "decision")
                self.kickoff_completed = True
                self.attack_build_up = True
                return self.kickTarget(strategyData, strategyData.mypos, target_pos)
            else:
                return self.move(np.array([-0.5, 0.0]))

        position = strategyData.GetKickoffPosition()
        return self.move(position)

    def HandleCornerKick(self, strategyData):
        """CORNER KICK: Wingers assist striker"""
        drawer = self.world.draw
        
        if strategyData.player_unum == strategyData.active_player_unum:
            drawer.annotation((0, 10.5), "CORNER KICK: WINGER ASSIST", drawer.Color.yellow, "status")
            
            if strategyData.ball_dist < 0.8:
                # Look for striker (player 3) or wingers in good position
                best_receiver = None
                best_position = None
                max_score = -9999
                
                # Check striker and wingers
                for i in [3, 2, 4]:  # Prefer striker, then wingers
                    if strategyData.teammate_positions[i-1] is not None:
                        pos = strategyData.teammate_positions[i-1]
                        score = 0
                        
                        # Bonus for being in attacking position
                        if pos[0] > 8:
                            score += 100
                        # Bonus for striker
                        if i == 3:
                            score += 50
                        # Bonus for being open
                        min_opp_dist = 10
                        for opp_pos in strategyData.opponent_positions:
                            if opp_pos is not None:
                                dist = np.linalg.norm(pos - opp_pos)
                                min_opp_dist = min(min_opp_dist, dist)
                        score += min_opp_dist * 3
                        
                        if score > max_score:
                            max_score = score
                            best_receiver = i
                            best_position = pos
                
                if best_receiver:
                    drawer.annotation((0, 9.5), f"Corner to {best_receiver}", drawer.Color.green, "decision")
                    return self.kickTarget(strategyData, strategyData.mypos, best_position)
                else:
                    # Cross to striker position
                    target_pos = np.array([10, 0])
                    drawer.annotation((0, 9.5), "Cross to center", drawer.Color.blue, "decision")
                    return self.kickTarget(strategyData, strategyData.mypos, target_pos)
            else:
                return self.move(strategyData.ball_2d)
        else:
            # Wingers and striker get in attacking positions
            if strategyData.player_unum in [2, 3, 4]:
                position = self.GetWingerStrikerPosition(strategyData)
                return self.move(position)
            else:
                position = strategyData.GetCornerKickPosition()
                return self.move(position)

    def HandleFreeKick(self, strategyData):
        """Free-kick: Quick pass to start wingers-striker combination"""
        drawer = self.world.draw

        if strategyData.player_unum == strategyData.active_player_unum:
            drawer.annotation((0, 10.5), "FREE KICK: START ATTACK", drawer.Color.yellow, "status")

            if strategyData.ball_dist < 0.8:
                # Quick pass to winger or striker
                receiver = None
                # Prefer players in space
                for i in [2, 3, 4]:
                    if strategyData.teammate_positions[i-1] is not None:
                        pos = strategyData.teammate_positions[i-1]
                        if pos[0] > strategyData.mypos[0]:  # Forward pass
                            receiver = i
                            target_pos = pos
                            break
                
                if receiver:
                    drawer.annotation((0, 9.5), f"Free kick to {receiver}", drawer.Color.green, "decision")
                    self.set_piece_completed = True
                    self.attack_build_up = True
                    return self.kickTarget(strategyData, strategyData.mypos, target_pos)
                else:
                    # Pass to space
                    target_pos = np.array([5.0, 0.0])
                    drawer.annotation((0, 9.5), "Pass to space", drawer.Color.blue, "decision")
                    self.set_piece_completed = True
                    self.attack_build_up = True
                    return self.kickTarget(strategyData, strategyData.mypos, target_pos)
            else:
                return self.move(strategyData.ball_2d)

        # Wingers and striker get ready for attack
        if strategyData.player_unum in [2, 3, 4]:
            position = self.GetWingerStrikerPosition(strategyData)
            return self.move(position)
        else:
            position = strategyData.GetFreeKickPosition()
            return self.move(position)

    def HandleOpponentSetPiece(self, strategyData):
        """DEFEND AGAINST OPPONENT SET PIECES"""
        drawer = self.world.draw
        drawer.annotation((0, 10.5), "DEFENSIVE POSITIONING", drawer.Color.blue, "status")
        
        # Get to defensive formation
        position = strategyData.GetDefensivePosition()
        return self.move(position)

    def HandleNormalPlay(self, strategyData):
        """WINGERS ASSIST STRIKER: Passing combinations to create shots"""
        drawer = self.world.draw
        
        # If I should chase ball, be the playmaker
        if strategyData.ShouldIChaseBall():
            return self.HandlePlaymaker(strategyData)
        else:
            return self.HandleWingerStrikerSupport(strategyData)

    def HandlePlaymaker(self, strategyData):
        """BALL CARRIER: Create opportunities with wingers and striker"""
        drawer = self.world.draw
        drawer.annotation((0, 10.5), "PLAYMAKER", drawer.Color.red, "status")
        
        if strategyData.ball_dist < 1.0:  # Close to ball
            # SHOOT if in good position
            if strategyData.ShouldShoot():
                shoot_target = strategyData.GetOptimalShotTarget()
                drawer.annotation((0, 10), "SHOOTING!", drawer.Color.red, "decision")
                return self.kickTarget(strategyData, strategyData.mypos, shoot_target)
            
            # PRIORITY: Pass to winger or striker in better position
            receiver, receiver_pos = self.GetBestWingerStrikerReceiver(strategyData)
            if receiver and receiver_pos is not None:
                # Only pass if receiver is in better attacking position
                if receiver_pos[0] > strategyData.mypos[0] or (receiver == 3 and receiver_pos[0] > 8):
                    drawer.annotation((0, 10), f"Pass to {receiver} at {receiver_pos}", drawer.Color.green, "decision")
                    # Draw passing line
                    drawer.line(strategyData.mypos, receiver_pos, 1, drawer.Color.green, "pass_line")
                    return self.kickTarget(strategyData, strategyData.mypos, receiver_pos)
            
            # Dribble to create better passing angle
            if strategyData.mypos[0] < 10:
                # Dribble toward winger positions or center
                if strategyData.player_unum == 2:  # Left winger
                    dribble_target = np.array([min(strategyData.mypos[0] + 2, 10), -3])
                elif strategyData.player_unum == 4:  # Right winger
                    dribble_target = np.array([min(strategyData.mypos[0] + 2, 10), 3])
                else:  # Striker or other
                    dribble_target = np.array([min(strategyData.mypos[0] + 2, 12), 0])
                drawer.annotation((0, 10), "Dribbling to create space", drawer.Color.blue, "decision")
                return self.move(dribble_target)
            else:
                # Force shot from good position
                shoot_target = np.array([15, 0])
                drawer.annotation((0, 10), "FORCING SHOT!", drawer.Color.red, "decision")
                return self.kickTarget(strategyData, strategyData.mypos, shoot_target)
        else:
            # Chase the ball
            drawer.annotation((0, 10), "Chasing ball", drawer.Color.orange, "decision")
            return self.move(strategyData.ball_2d)

    def HandleWingerStrikerSupport(self, strategyData):
        """WINGERS & STRIKER: Move to support positions and create passing options"""
        drawer = self.world.draw
        
        if strategyData.player_unum in [2, 3, 4]:  # Wingers and striker
            drawer.annotation((0, 10.5), f"ATTACKER {strategyData.player_unum}", drawer.Color.blue, "status")
            
            # Get dynamic winger/striker position
            position = self.GetWingerStrikerPosition(strategyData)
            
            # Draw movement line
            drawer.line(strategyData.mypos, position, 1, drawer.Color.blue, "move_line")
            drawer.annotation(position, f"P{strategyData.player_unum}", drawer.Color.blue, f"pos{strategyData.player_unum}")
            
            # If ball comes to me in good position, shoot or pass
            if strategyData.ball_dist < 1.5:
                if strategyData.ShouldShoot():
                    shoot_target = np.array([15, 0])
                    drawer.annotation((0, 10), "SHOOTING FROM SUPPORT!", drawer.Color.red, "decision")
                    return self.kickTarget(strategyData, strategyData.mypos, shoot_target)
                else:
                    # Quick one-touch pass to another attacker
                    receiver, receiver_pos = self.GetBestWingerStrikerReceiver(strategyData)
                    if receiver and receiver_pos is not None:
                        drawer.annotation((0, 10), f"Quick pass to {receiver}", drawer.Color.green, "decision")
                        drawer.line(strategyData.mypos, receiver_pos, 1, drawer.Color.green, "quick_pass")
                        return self.kickTarget(strategyData, strategyData.mypos, receiver_pos)
            
            return self.move(position)
        else:
            # Defensive players maintain formation
            drawer.annotation((0, 10.5), "SUPPORT", drawer.Color.green, "status")
            position = strategyData.GetFormationPosition()
            return self.move(position)

    def GetWingerStrikerPosition(self, strategyData):
        """Calculate optimal positions for wingers and striker to support attack"""
        ball_pos = strategyData.ball_2d
        my_unum = strategyData.player_unum
        
        if my_unum == 2:  # Left winger
            # Position to receive passes and create width
            base_x = min(ball_pos[0] + 2, 11)
            base_y = -4  # Wide but not too wide
            
            # Adjust based on ball position - get closer in final third
            if ball_pos[0] > 8:
                base_x = 9
                base_y = -3  # Cut inside for shot
                
        elif my_unum == 3:  # Striker
            # Central position, always looking to get in scoring position
            base_x = min(ball_pos[0] + 3, 12)
            base_y = 0
            
            # Move to create space - if ball on wings, move to far post
            if ball_pos[1] < -2:  # Ball on left wing
                base_y = 2  # Move to right post
            elif ball_pos[1] > 2:  # Ball on right wing
                base_y = -2  # Move to left post
                
        elif my_unum == 4:  # Right winger
            base_x = min(ball_pos[0] + 2, 11)
            base_y = 4  # Wide but not too wide
            
            if ball_pos[0] > 8:
                base_x = 9
                base_y = 3  # Cut inside for shot
        
        # Avoid standing on teammates
        final_pos = np.array([base_x, base_y])
        for i, teammate_pos in enumerate(strategyData.teammate_positions):
            if teammate_pos is None or i+1 == my_unum:
                continue
            dist = np.linalg.norm(final_pos - teammate_pos)
            if dist < 2.0:
                # Small adjustment to avoid clustering
                if my_unum == 2:
                    final_pos[1] -= 0.5
                elif my_unum == 4:
                    final_pos[1] += 0.5
                else:
                    final_pos[1] = 1.5 if final_pos[1] < 0 else -1.5
        
        return final_pos

    def GetBestWingerStrikerReceiver(self, strategyData):
        """Find the best winger or striker to pass to"""
        best_receiver = None
        best_position = None
        best_score = -9999
        
        # Only consider wingers and striker (players 2, 3, 4)
        for i in [2, 3, 4]:
            if i == strategyData.player_unum:
                continue
                
            teammate_pos = strategyData.teammate_positions[i-1]
            if teammate_pos is None:
                continue
                
            score = 0
            
            # Strong preference for forward passes
            if teammate_pos[0] > strategyData.mypos[0]:
                score += 200
            else:
                continue  # No backward passes in attack
                
            # Bonus for striker in central positions
            if i == 3:  # Striker
                score += 100
                # Extra bonus for striker in scoring position
                if teammate_pos[0] > 8:
                    score += 150
                    
            # Bonus for wingers in advanced positions
            if i in [2, 4] and teammate_pos[0] > 8:
                score += 100
                
            # Bonus for being open (far from opponents)
            min_opp_dist = 10
            for opp_pos in strategyData.opponent_positions:
                if opp_pos is not None:
                    dist = np.linalg.norm(teammate_pos - opp_pos)
                    min_opp_dist = min(min_opp_dist, dist)
            score += min_opp_dist * 3
            
            # Small penalty for very long passes
            pass_dist = np.linalg.norm(teammate_pos - strategyData.mypos)
            score -= pass_dist * 0.1
            
            if score > best_score:
                best_score = score
                best_receiver = i
                best_position = teammate_pos
                
        return best_receiver, best_position

    # Fat proxy methods
    def fat_proxy_kick(self):
        w = self.world
        r = self.world.robot 
        ball_2d = w.ball_abs_pos[:2]
        my_head_pos_2d = r.loc_head_position[:2]

        if np.linalg.norm(ball_2d - my_head_pos_2d) < 0.25:
            self.fat_proxy_cmd += f"(proxy kick 10 {M.normalize_deg( self.kick_direction  - r.imu_torso_orientation ):.2f} 20)" 
            self.fat_proxy_walk = np.zeros(3)
            return True
        else:
            self.fat_proxy_move(ball_2d-(-0.1,0), None, True)
            return False

    def fat_proxy_move(self, target_2d, orientation, is_orientation_absolute):
        r = self.world.robot
        target_dist = np.linalg.norm(target_2d - r.loc_head_position[:2])
        target_dir = M.target_rel_angle(r.loc_head_position[:2], r.imu_torso_orientation, target_2d)

        if target_dist > 0.1 and abs(target_dir) < 8:
            self.fat_proxy_cmd += (f"(proxy dash {100} {0} {0})")
            return

        if target_dist < 0.1:
            if is_orientation_absolute:
                orientation = M.normalize_deg( orientation - r.imu_torso_orientation )
            target_dir = np.clip(orientation, -60, 60)
            self.fat_proxy_cmd += (f"(proxy dash {0} {0} {target_dir:.1f})")
        else:
            self.fat_proxy_cmd += (f"(proxy dash {20} {0} {target_dir:.1f})")
            