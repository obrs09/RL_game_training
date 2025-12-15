import pyautogui
from interface.game_interface import GameInterface

class FlappyBirdInterface(GameInterface):
    """Flappy Bird 游戏交互实现"""
    
    def __init__(self):
        self.actions = {
            0: self._no_op,
            1: self._jump,
        }
    
    @property
    def action_space_size(self) -> int:
        return 2  # [无操作, 跳跃]
    
    @property
    def observation_shape(self) -> tuple:
        return (84, 84, 1)  # 灰度图
    
    def execute_action(self, action: int) -> None:
        """执行动作"""
        if action in self.actions:
            self.actions[action]()
    
    def _no_op(self):
        """无操作"""
        pass
    
    def _jump(self):
        """跳跃"""
        pyautogui.press('space')
    
    def reset(self) -> None:
        """重置游戏"""
        pyautogui.press('r')
    
    def is_game_over(self) -> bool:
        """判断游戏是否结束（需要从画面识别）"""
        # 这里应该通过图像识别实现，暂时返回 False
        return False
