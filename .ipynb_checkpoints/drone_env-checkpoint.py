import gymnasium as gym
import numpy as np
from gymnasium import spaces
from game.game_engine import DroneGame

class DroneA2CEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.game = DroneGame(render_mode=render_mode)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)
        self.action_space = spaces.MultiBinary(3)
        self.prev_distance = 0.0
        self.no_progress_steps = 0
        self.best_distance = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        state_dict = self.game.reset()
        self.prev_distance = state_dict['distance_to_platform']
        self.best_distance = state_dict['distance_to_platform'] 
        self.no_progress_steps = 0
        return self._dict_to_array(state_dict), {}

    def step(self, action):
        action_dict = {
            'main_thrust': int(action[0]),
            'left_thrust': int(action[1]),
            'right_thrust': int(action[2])
        }
        
        state_dict, base_reward, done, info = self.game.step(action_dict)

        reward = -0.1
        
        current_distance = state_dict['distance_to_platform']
        distance_delta = self.prev_distance - current_distance
        speed = state_dict['speed']

        is_close = current_distance < 0.2  
        is_slow = speed < 0.2
        
        if not done:
            reward += distance_delta *15.0

            if is_close and is_slow:
                reward += 0.1

            if current_distance < self.best_distance - 0.005:
                self.best_distance = current_distance
                self.no_progress_steps = 0
            else:
                self.no_progress_steps += 1
            
            if self.no_progress_steps > 150: 
                done = True 
                reward -= 45.0

        if state_dict['landed']:
            reward += 200.0 
        elif state_dict['crashed']:
            if state_dict['drone_fuel'] <= 0.0:
                reward -= 85.0
            else:
                reward -= 75.0
                
        self.prev_distance = current_distance

        return self._dict_to_array(state_dict), reward, done, False, info

    def _dict_to_array(self, state_dict):
        return np.array([
            state_dict['drone_x'], state_dict['drone_y'], state_dict['drone_vx'],
            state_dict['drone_vy'], state_dict['drone_angle'], state_dict['drone_angular_vel'],
            state_dict['drone_fuel'], state_dict['platform_x'], state_dict['platform_y'],
            state_dict['distance_to_platform'], state_dict['dx_to_platform'], state_dict['dy_to_platform'],
            state_dict['speed'], float(state_dict['landed']), float(state_dict['crashed'])
        ], dtype=np.float32)

    def render(self):
        self.game.render()

    def close(self):
        self.game.close()