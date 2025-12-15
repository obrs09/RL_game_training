import argparse
from pathlib import Path
from env.rl_env import GameEnv
from env.config import get_config, list_available_configs
from stable_baselines3 import PPO
from utils.screenshot_manager import ScreenshotManager
from utils.roi_visualizer import ROIVisualizer
from utils.image_processor import ImageProcessor
import time, cv2
import numpy as np

def _calculate_final_shape(shape: tuple, roi_config, scale_factor: float) -> tuple:
    """
    计算最终观察形状：
    原始形状 -> ROI 裁剪后的形状 -> 缩放后的形状
    """
    h, w = shape[:2]
    
    # 计算 ROI 裁剪后的大小
    if roi_config.enabled:
        roi_h = int(h * (roi_config.y_end - roi_config.y_start))
        roi_w = int(w * (roi_config.x_end - roi_config.x_start))
    else:
        roi_h, roi_w = h, w
    
    # 计算缩放后的大小
    final_h = int(roi_h * scale_factor)
    final_w = int(roi_w * scale_factor)
    
    # 保留其他维度（如 channels）
    final_shape = (final_h, final_w)
    if len(shape) > 2:
        final_shape = final_shape + shape[2:]
    
    return final_shape

def train(config_name: str = "default", total_timesteps: int = 100000):
    """训练模式"""
    print(f"[TRAIN] 使用配置: {config_name}")
    full_config = get_config(config_name)
    game_config = full_config.game
    ppo_config = full_config.ppo
    roi_config = full_config.roi
    scale_factor = full_config.scale_factor
    
    final_shape = _calculate_final_shape(game_config.observation_shape, roi_config, scale_factor)
    
    env = GameEnv(config_name=config_name, debug=False)
    
    # 从配置创建 PPO 模型
    model = PPO(
        ppo_config.policy,
        env,
        verbose=1,
        learning_rate=ppo_config.learning_rate,
        n_steps=ppo_config.n_steps,
        batch_size=ppo_config.batch_size,
        n_epochs=ppo_config.n_epochs,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
        clip_range=ppo_config.clip_range,
        ent_coef=ppo_config.ent_coef,
        vf_coef=ppo_config.vf_coef,
        max_grad_norm=ppo_config.max_grad_norm,
        use_sde=ppo_config.use_sde,
    )
    
    print(f"[TRAIN] PPO 参数:")
    print(f"  Learning Rate: {ppo_config.learning_rate}")
    print(f"  N Steps: {ppo_config.n_steps}")
    print(f"  Batch Size: {ppo_config.batch_size}")
    print(f"  Gamma: {ppo_config.gamma}")
    print(f"  GAE Lambda: {ppo_config.gae_lambda}")
    print(f"  缩放因子: {scale_factor}")
    print(f"  最终观察形状: {final_shape}")
    
    model.learn(total_timesteps=total_timesteps)
    
    save_path = Path("models") / f"ppo_{config_name}_{int(time.time())}.zip"
    save_path.parent.mkdir(exist_ok=True)
    model.save(save_path)
    print(f"[TRAIN] 模型已保存: {save_path}")
    env.close()

def debug(config_name: str = "default", max_steps: int = 500, save_screenshots: bool = True):
    """调试模式：先验证 ROI，再运行游戏"""
    print(f"\n{'='*60}")
    print(f"[DEBUG] 游戏配置: {config_name}")
    print(f"[DEBUG] 最大步数: {max_steps}")
    print(f"[DEBUG] 保存截图: {save_screenshots}")
    print(f"{'='*60}\n")
    
    full_config = get_config(config_name)
    game_config = full_config.game
    roi_config = full_config.roi
    screenshot_config = full_config.screenshot
    scale_factor = full_config.scale_factor
    
    final_shape = _calculate_final_shape(game_config.observation_shape, roi_config, scale_factor)
    
    print(f"[DEBUG] ROI 配置:")
    print(f"  启用: {roi_config.enabled}")
    print(f"  X 范围: {roi_config.x_start:.0%} - {roi_config.x_end:.0%}")
    print(f"  Y 范围: {roi_config.y_start:.0%} - {roi_config.y_end:.0%}")
    print(f"  说明: {roi_config.description}")
    print(f"\n[DEBUG] 图片缩放配置:")
    print(f"  缩放因子: {scale_factor}")
    print(f"  配置的观察形状: {game_config.observation_shape}")
    print(f"  最终观察形状: {final_shape}\n")
    
    env = GameEnv(
        config_name=config_name,
        debug=True,
        save_screenshots=save_screenshots
    )
    
    screenshot_manager = None
    if save_screenshots and screenshot_config.enabled_in_debug:
        screenshot_manager = ScreenshotManager(config_name=config_name)
    
    # === ROI 验证步骤 ===
    print("[DEBUG] ========== ROI 验证阶段 ==========")
    print("[DEBUG] 正在获取游戏画面...")
    
    try:
        # 获取第一帧
        obs, info = env.reset()
        raw_frame = env.last_raw_frame
        
        if raw_frame is not None:
            print("[DEBUG] ✓ 成功获取游戏画面")
            print(f"[DEBUG] 原始画面尺寸: {raw_frame.shape[1]}x{raw_frame.shape[0]}")
            
            # 创建 ROI 裁剪画面
            image_processor = ImageProcessor()
            roi_cropped = image_processor.preprocess(
                raw_frame,
                final_shape,
                roi_config,
                scale_factor=scale_factor
            )
            
            print(f"[DEBUG] 处理后尺寸: {roi_cropped.shape}")
            
            # 创建对比图
            if roi_config.enabled:
                comparison = ROIVisualizer.create_comparison(
                    raw_frame, roi_config, image_processor
                )
                print("[DEBUG] ✓ 已创建 ROI 对比图")
            else:
                comparison = None
                print("[DEBUG] ℹ ROI 未启用，使用整个画面")
            
            # 保存 ROI 验证图
            if screenshot_manager:
                roi_dir = screenshot_manager.save_roi_verification(
                    raw_frame, 
                    cv2.cvtColor(roi_cropped, cv2.COLOR_GRAY2BGR) 
                    if len(roi_cropped.shape) == 2 or roi_cropped.shape[2] == 1 
                    else roi_cropped,
                    roi_config,
                    comparison
                )
                
                print(f"[DEBUG] ✓ ROI 验证文件已保存")
                print(f"[DEBUG]   位置: {roi_dir}")
                print(f"[DEBUG]   包含:")
                print(f"[DEBUG]   - 00_original.jpg (原始画面)")
                print(f"[DEBUG]   - 01_roi_cropped.jpg (ROI 裁剪后)")
                print(f"[DEBUG]   - 02_comparison.jpg (对比图)")
                print(f"[DEBUG]   - roi_config.txt (配置说明)")
            
            print("\n[DEBUG] 请检查上述文件，确认 ROI 区域选择是否正确！")
            print("[DEBUG] ========================================\n")
            
            # 询问是否继续
            user_input = input("[DEBUG] 是否继续运行游戏? (y/n, 默认y): ").strip().lower()
            if user_input in ['n', 'no']:
                print("[DEBUG] 用户选择退出")
                env.close()
                return
        else:
            print("[DEBUG] ✗ 无法获取游戏画面，请检查窗口是否打开")
            env.close()
            return
    
    except Exception as e:
        print(f"[DEBUG] ✗ ROI 验证失败: {e}")
        env.close()
        return
    
    # === 游戏运行阶段 ===
    print("[DEBUG] ========== 游戏运行阶段 ==========\n")
    
    obs, info = env.reset()
    episode_reward = 0
    
    try:
        for step in range(max_steps):
            # 随机动作
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            
            # 只在指定间隔保存截图
            if screenshot_manager and env._should_save_screenshot():
                debug_info = {
                    'reward': reward,
                    'episode_reward': episode_reward,
                    'action': action,
                }
                screenshot_manager.save_frame(env.last_raw_frame, step, debug_info)
            
            # 打印调试信息
            if step % 50 == 0:
                print(f"[DEBUG] Step {step:5d}: reward={reward:7.3f}, "
                      f"ep_reward={episode_reward:8.3f}, "
                      f"action={action}, terminated={terminated}")
            
            if terminated or truncated:
                print(f"[DEBUG] 游戏结束! 总奖励: {episode_reward:.2f}")
                episode_reward = 0
                obs, info = env.reset()
    
    except KeyboardInterrupt:
        print("\n[DEBUG] 游戏运行中断")
    
    finally:
        if screenshot_manager:
            screenshot_manager.create_summary(
                screenshot_manager.get_frame_count(),
                {
                    'config': config_name,
                    'steps': step,
                    'roi_enabled': roi_config.enabled,
                    'screenshot_interval': screenshot_config.interval,
                }
            )
            print(f"\n[DEBUG] 游戏截图已保存到: {screenshot_manager.get_session_dir()}")
        env.close()

def play(model_path: str, config_name: str = "default", episodes: int = 1):
    """游玩模式：使用训练好的模型"""
    print(f"[PLAY] 加载模型: {model_path}")
    full_config = get_config(config_name)
    scale_factor = full_config.scale_factor
    final_shape = _calculate_final_shape(full_config.game.observation_shape, full_config.roi, scale_factor)
    
    print(f"[PLAY] 缩放因子: {scale_factor}, 最终观察形状: {final_shape}")
    
    env = GameEnv(config_name=config_name, debug=True)
    model = PPO.load(model_path, env=env)
    
    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0
        step = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            step += 1
            done = terminated or truncated
        
        print(f"[PLAY] Episode {ep+1}: 总奖励={ep_reward:.2f}, 步数={step}")
    
    env.close()

def list_configs():
    """列出所有可用配置"""
    configs = list_available_configs()
    print("可用的游戏配置:")
    for config in configs:
        print(f"  - {config}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI 游戏训练框架")
    parser.add_argument("mode", choices=["train", "debug", "play", "list"], 
                       help="运行模式")
    parser.add_argument("--config", default="default", 
                       help="游戏配置名")
    parser.add_argument("--steps", type=int, default=100000, 
                       help="训练步数（仅train模式）")
    parser.add_argument("--model", 
                       help="游玩时的模型路径（仅play模式）")
    parser.add_argument("--debug-steps", type=int, default=500,
                       help="调试模式的最大步数")
    parser.add_argument("--no-screenshot", action="store_true",
                       help="调试模式下不保存截图")
    parser.add_argument("--episodes", type=int, default=1,
                       help="游玩的集数")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train(args.config, args.steps)
    elif args.mode == "debug":
        debug(args.config, args.debug_steps, not args.no_screenshot)
    elif args.mode == "play":
        if not args.model:
            raise ValueError("play 模式需要指定 --model 参数")
        play(args.model, args.config, args.episodes)
    elif args.mode == "list":
        list_configs()
