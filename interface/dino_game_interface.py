import pyautogui
import time
from interface.game_interface import GameInterface

class DinoGameInterface(GameInterface):
    """Chrome 恐龙小游戏交互实现"""
    
    def __init__(self):
        self.actions = {
            0: self._no_op,      # 无操作
            1: self._jump,       # 跳跃
            2: self._duck,       # 蹲下
        }
        self.last_action_time = 0
        self.action_cooldown = 0.02  # 动作冷却时间
    
    @property
    def action_space_size(self) -> int:
        return 3  # [无操作, 跳跃, 蹲下]
    
    @property
    def observation_shape(self) -> tuple:
        return (84, 84, 1)  # 灰度图
    
    def execute_action(self, action: int) -> None:
        """执行动作"""
        # 冷却控制，避免按键过于频繁
        if time.time() - self.last_action_time < self.action_cooldown:
            return
        
        if action in self.actions:
            self.actions[action]()
            self.last_action_time = time.time()
    
    def _no_op(self):
        """无操作"""
        pass
    
    def _jump(self):
        """跳跃"""
        pyautogui.press('space')
    
    def _duck(self):
        """蹲下（按住按键）"""
        pyautogui.keyDown('down')
        time.sleep(0.1)
        pyautogui.keyUp('down')
    
    def reset(self) -> None:
        """重置游戏（按 space 开始新游戏）"""
        pyautogui.press('space')
        time.sleep(0.5)
    
    def is_game_over(self) -> bool:
        """判断游戏是否结束（通过图像识别实现）"""
        # 此方法由环境类通过图像识别调用
        return False
