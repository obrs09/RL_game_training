import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
import json

class ScreenshotManager:
    """游戏截图管理器"""
    
    def __init__(self, output_dir: str = "screenshots", config_name: str = "default"):
        """
        Args:
            output_dir: 截图输出目录
            config_name: 游戏配置名称
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 为本次运行创建时间戳目录
        self.session_dir = self.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir.mkdir(exist_ok=True)
        
        self.config_name = config_name
        self.frame_count = 0
        self.frame_data = []  # 记录所有帧的数据
    
    def save_frame(self, frame: np.ndarray, step: int, info: Optional[dict] = None) -> Path:
        """
        保存单帧图像及其坐标信息
        Args:
            frame: BGR 图像
            step: 当前步数
            info: 额外信息字典
        Returns:
            保存的图像路径
        """
        self.frame_count += 1
        
        # 添加坐标标注
        annotated = self._annotate_frame(frame, step, info)
        
        # 保存图像
        filename = f"frame_{self.frame_count:06d}_step_{step:06d}.jpg"
        filepath = self.session_dir / filename
        cv2.imwrite(str(filepath), annotated)
        
        # 记录帧数据
        frame_record = {
            'frame_id': self.frame_count,
            'step': step,
            'timestamp': datetime.now().isoformat(),
            'info': info or {}
        }
        self.frame_data.append(frame_record)
        
        return filepath
    
    def _annotate_frame(self, frame: np.ndarray, step: int, info: Optional[dict] = None) -> np.ndarray:
        """
        在画面上标注坐标和信息
        Args:
            frame: 原始图像
            step: 当前步数
            info: 额外信息
        Returns:
            标注后的图像
        """
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # 标注坐标轴
        self._draw_coordinate_grid(annotated)
        
        # 标注步数和时间
        timestamp = datetime.now().strftime("%H:%M:%S")
        text = f"Step: {step} | Time: {timestamp}"
        cv2.putText(annotated, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 255, 0), 2)
        
        # 标注额外信息
        if info:
            y_offset = 60
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    text = f"{key}: {value:.3f}"
                elif isinstance(value, bool):
                    text = f"{key}: {value}"
                else:
                    text = f"{key}: {value}"
                
                cv2.putText(annotated, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                           0.5, (0, 255, 0), 1)
                y_offset += 25
        
        return annotated
    
    def _draw_coordinate_grid(self, frame: np.ndarray, spacing: int = 100):
        """
        绘制坐标网格
        Args:
            frame: 图像
            spacing: 网格间距
        """
        h, w = frame.shape[:2]
        color = (100, 100, 100)  # 灰色
        thickness = 1
        
        # 竖线
        for x in range(0, w, spacing):
            cv2.line(frame, (x, 0), (x, h), color, thickness)
            # 标注 x 坐标
            if x > 0:  # 避免在原点重复标注
                cv2.putText(frame, str(x), (x, 20), cv2.FONT_HERSHEY_SIMPLEX,
                           0.4, (200, 200, 200), 1)
        
        # 横线
        for y in range(0, h, spacing):
            cv2.line(frame, (0, y), (w, y), color, thickness)
            # 标注 y 坐标
            if y > 0:  # 避免在原点重复标注
                cv2.putText(frame, str(y), (5, y), cv2.FONT_HERSHEY_SIMPLEX,
                           0.4, (200, 200, 200), 1)
        
        # 标注边界
        cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 255, 0), 2)
    
    def get_session_dir(self) -> Path:
        """获取当前会话目录"""
        return self.session_dir
    
    def create_summary(self, total_frames: int, episode_info: Optional[dict] = None):
        """创建截图会话总结"""
        summary_file = self.session_dir / "summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=== 游戏截图会话总结 ===\n")
            f.write(f"会话目录: {self.session_dir}\n")
            f.write(f"游戏配置: {self.config_name}\n")
            f.write(f"总帧数: {total_frames}\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            if episode_info:
                f.write("\n=== 游戏信息 ===\n")
                for key, value in episode_info.items():
                    f.write(f"{key}: {value}\n")
            
            f.write("\n=== 坐标说明 ===\n")
            f.write("画面上的网格线和坐标表示原始游戏画面的像素坐标。\n")
            f.write("用于精确定位游戏中的元素（如恐龙、障碍物等）。\n")
            f.write("\n每条网格线间距为 100 像素。\n")
        
        # 保存帧数据为 JSON
        frames_json = self.session_dir / "frames_data.json"
        with open(frames_json, 'w', encoding='utf-8') as f:
            json.dump(self.frame_data, f, indent=2, ensure_ascii=False)
    
    def get_frame_count(self) -> int:
        """获取已保存的帧数"""
        return self.frame_count
    
    def save_roi_verification(self, original_frame: np.ndarray, roi_frame: np.ndarray, 
                             roi_config, comparison_frame: Optional[np.ndarray] = None) -> Path:
        """
        保存 ROI 验证图（用于检查 ROI 配置是否正确）
        Args:
            original_frame: 原始画面
            roi_frame: ROI 裁剪后的画面
            roi_config: ROI 配置
            comparison_frame: 对比图
        Returns:
            保存的路径
        """
        # 创建 ROI 验证目录
        roi_dir = self.session_dir / "roi_verification"
        roi_dir.mkdir(exist_ok=True)
        
        # 保存原始画面
        original_path = roi_dir / "00_original.jpg"
        cv2.imwrite(str(original_path), original_frame)
        
        # 保存 ROI 裁剪画面
        roi_path = roi_dir / "01_roi_cropped.jpg"
        cv2.imwrite(str(roi_path), roi_frame)
        
        # 保存对比图
        if comparison_frame is not None:
            comparison_path = roi_dir / "02_comparison.jpg"
            cv2.imwrite(str(comparison_path), comparison_frame)
        
        # 保存 ROI 配置说明
        config_file = roi_dir / "roi_config.txt"
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write("=== ROI 配置验证 ===\n\n")
            f.write(f"启用: {roi_config.enabled}\n")
            f.write(f"X 范围: {roi_config.x_start:.0%} - {roi_config.x_end:.0%}\n")
            f.write(f"Y 范围: {roi_config.y_start:.0%} - {roi_config.y_end:.0%}\n")
            f.write(f"\n说明: {roi_config.description}\n")
            f.write(f"\n原始画面尺寸: {original_frame.shape[1]}x{original_frame.shape[0]}\n")
            f.write(f"ROI 裁剪后尺寸: {roi_frame.shape[1]}x{roi_frame.shape[0]}\n")
        
        print(f"[INFO] ROI 验证图已保存到: {roi_dir}")
        
        return roi_dir
