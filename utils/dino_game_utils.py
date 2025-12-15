import cv2
import numpy as np

class DinoGameDetector:
    """恐龙游戏状态检测器"""
    
    # 游戏中的颜色范围（BGR）
    DINO_COLOR_RANGE = ([150, 150, 150], [200, 200, 200])  # 灰色恐龙
    CACTUS_COLOR_RANGE = ([80, 80, 80], [120, 120, 120])   # 深灰色仙人掌
    GAME_OVER_TEXT_REGION = (0.35, 0.35, 0.65, 0.65)       # 游戏结束文字区域
    
    @staticmethod
    def detect_collision(frame: np.ndarray) -> bool:
        """
        检测是否发生碰撞
        Args:
            frame: BGR 彩色图像
        Returns:
            是否碰撞
        """
        # 灰度化
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 二值化：提取游戏元素
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        # 恐龙通常在左下方，仙人掌在右侧
        h, w = frame.shape[:2]
        dino_region = binary[int(h*0.7):, :int(w*0.3)]
        cactus_region = binary[int(h*0.5):, int(w*0.3):]
        
        # 检测碰撞：恐龙区域和仙人掌区域的重叠
        dino_pixels = np.count_nonzero(dino_region)
        cactus_pixels = np.count_nonzero(cactus_region)
        
        # 如果两个区域都有较多像素，则可能发生碰撞
        return dino_pixels > 50 and cactus_pixels > 50
    
    @staticmethod
    def detect_game_over(frame: np.ndarray) -> bool:
        """
        检测游戏是否结束
        Args:
            frame: BGR 彩色图像
        Returns:
            游戏是否结束
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # "GAME OVER" 文字通常在屏幕中心，用黑色显示
        h, w = gray.shape
        y1, y2 = int(h*0.3), int(h*0.6)
        x1, x2 = int(w*0.25), int(w*0.75)
        region = gray[y1:y2, x1:x2]
        
        # 检测黑色像素（文字）
        black_pixels = np.count_nonzero(region < 100)
        text_ratio = black_pixels / region.size
        
        # 如果黑色像素比例足够高，说明有文字（游戏结束）
        return text_ratio > 0.05
    
    @staticmethod
    def extract_game_area(frame: np.ndarray) -> np.ndarray:
        """
        提取游戏主要区域
        Args:
            frame: 原始帧
        Returns:
            游戏区域
        """
        h, w = frame.shape[:2]
        # 去除顶部和底部的UI
        game_area = frame[int(h*0.15):int(h*0.95), :]
        return game_area
    
    @staticmethod
    def get_obstacle_distance(frame: np.ndarray) -> float:
        """
        估计最近的障碍物距离
        Args:
            frame: BGR 彩色图像
        Returns:
            距离（像素，0-1 的归一化值）
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        h, w = binary.shape
        dino_x = int(w * 0.15)
        
        # 从右到左扫描，找最近的障碍物
        obstacle_region = binary[:, dino_x:]
        
        # 检测竖向边缘（仙人掌的特征）
        edges = cv2.Canny(obstacle_region, 50, 150)
        
        # 找到最左边的边缘
        for x in range(obstacle_region.shape[1]):
            if np.count_nonzero(edges[:, x]) > 10:
                distance = x / w
                return min(distance, 1.0)
        
        return 1.0  # 没有障碍物
