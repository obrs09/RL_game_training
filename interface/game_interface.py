from abc import ABC, abstractmethod
import numpy as np

class GameInterface(ABC):
    """游戏交互接口基类（便于切换不同游戏）"""
    
    @property
    @abstractmethod
    def action_space_size(self) -> int:
        """返回动作空间大小"""
        pass
    
    @property
    @abstractmethod
    def observation_shape(self) -> tuple:
        """返回观察空间形状 (H, W, C)"""
        pass
    
    @abstractmethod
    def execute_action(self, action: int) -> None:
        """执行动作"""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """重置游戏状态"""
        pass
    
    @abstractmethod
    def is_game_over(self) -> bool:
        """判断游戏是否结束"""
        pass
