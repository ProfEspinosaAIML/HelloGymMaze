import os
import gym
from gym.envs.registration import register
import matplotlib.pyplot as plt

# --- Register the Maze environment ---
register(
    id="CustomMaze-v0",
    entry_point="gym_maze.envs.maze_env:MazeEnv",
)

# --- Build an absolute path to the maze file ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
maze_path = os.path.join(BASE_DIR, "gym_maze", "envs", "maze_samples", "maze2d_3x3.npy")
# Or: "maze2d_100x100.npy"

# --- Create environment ---
env = gym.make("CustomMaze-v0", maze_file=maze_path)

# --- Initialize rendering window ---
plt.ion()
fig, ax = plt.subplots()

# --- Run loop with random actions ---
obs, info = env.reset()
done = False

while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    frame = env.render(mode="ansi")  # returns RGB array
    ax.clear()
    ax.imshow(frame)
    plt.pause(0.01)

    done = terminated or truncated

env.close()
plt.ioff()
plt.show()
