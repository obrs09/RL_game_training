import pyautogui
import cv2
import numpy as np
from typing import Optional

class GameWindowCapture:
    """游戏窗口截图器"""
    
    def __init__(self, window_title: str):
        """
        Args:
            window_title: 游戏窗口标题（模糊匹配）
        """
        self.window_title = window_title
        self.hwnd = None
        self._find_window()
    
    def _find_window(self):
        """查找游戏窗口"""
        import pygetwindow as gw
        
        windows = gw.getWindowsWithTitle(self.window_title)
        if not windows:
            raise RuntimeError(f"未找到窗口: {self.window_title}")
        
        self.hwnd = windows[0]
        print(f"[CAPTURE] 找到窗口: {self.hwnd.title}")
    
    def capture(self) -> Optional[np.ndarray]:
        """截取游戏画面"""
        try:
            if not self.hwnd.isActive:
                self.hwnd.activate()
            
            x, y, w, h = self.hwnd.left, self.hwnd.top, self.hwnd.width, self.hwnd.height
            screenshot = pyautogui.screenshot(region=(x, y, w, h))
            frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            return frame
        except Exception as e:
            print(f"[CAPTURE] 截图失败: {e}")
            return None
    
    def get_window_size(self) -> tuple:
        """获取窗口尺寸"""
        return (self.hwnd.width, self.hwnd.height)
