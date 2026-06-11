import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import get_linear_fn
import torch

ENV_ID = "CarRacing-v3"

def build_envs(n_envs, frame_stack, seed):
    vec_cls = SubprocVecEnv if(n_envs>1) else DummyVecEnv
    train_env = make_vec_env(ENV_ID, n_envs=n_envs, seed=seed, vec_env_cls=vec_cls)
    train_env = VecFrameStack(train_env, n_stack=frame_stack)
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=seed+1000, vec_env_cls=DummyVecEnv)
    eval_env = VecFrameStack(eval_env, n_stack=frame_stack)
    return train_env, eval_env

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=500000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--frame-stack", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="tb_logs")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if(args.smoke):
        args.timesteps = 5000
        args.n_envs = 2

    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if(device=="cpu"):
        print("WARNING: no CUDA, CarRacing will be slow.")

    train_env, eval_env = build_envs(args.n_envs, args.frame_stack, args.seed)

    model = PPO(
        policy="CnnPolicy",
        env=train_env,
        learning_rate=get_linear_fn(1e-4, 0.0, 1.0),  # linear decay to 0
        n_steps=512,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        use_sde=True,
        sde_sample_freq=4,
        policy_kwargs=dict(log_std_init=-2.0, ortho_init=False),
        tensorboard_log=args.logdir,
        seed=args.seed,
        device=device,
        verbose=1,
    )

    save_freq = max(args.timesteps//(5*args.n_envs), 1)   # ~5 checkpoints
    eval_freq = max(args.timesteps//(10*args.n_envs), 1)  # ~10 eval points
    checkpoint_cb = CheckpointCallback(save_freq=save_freq, save_path=args.model_dir, name_prefix="ppo_carracing")
    eval_cb = EvalCallback(eval_env, best_model_save_path=args.model_dir, log_path=args.logdir, eval_freq=eval_freq, n_eval_episodes=5, deterministic=True)

    model.learn(total_timesteps=args.timesteps, callback=[checkpoint_cb, eval_cb])

    final_path = os.path.join(args.model_dir, "ppo_carracing_final")
    model.save(final_path)
    print(f"Saved final model to {final_path}.zip")

    train_env.close()
    eval_env.close()

if(__name__=="__main__"):
    main()