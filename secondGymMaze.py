import os
import gym
import copy
from gym.envs.registration import register
import matplotlib.pyplot as plt

class MDPTransitionWrapper(gym.Wrapper):
    """
    Adds:
      - get_state(): extract a *true env state* snapshot (not just observation)
      - set_state(state): restore that snapshot
      - transition(s, a): (s', r, terminated, truncated, info) using env.step(a)
    """

    # ---- minimal, practical defaults ----
    def get_state(self):
        u = self.env.unwrapped

        # Option A: env exposes a "state" attribute
        if hasattr(u, "state"):
            return copy.deepcopy(u.state)

        # Option B: many maze envs keep the agent position somewhere like:
        # u.maze_view.robot or u.maze_view.robot_pos, etc.
        # We'll try a couple of common patterns.
        if hasattr(u, "maze_view"):
            mv = u.maze_view
            # robot position might be stored as mv.robot (object) or mv.robot_pos (tuple/list)
            if hasattr(mv, "robot") and hasattr(mv.robot, "position"):
                return copy.deepcopy(mv.robot.position)
            if hasattr(mv, "robot_pos"):
                return copy.deepcopy(mv.robot_pos)

        # Fallback: treat observation as state (works only if obs fully determines state)
        obs = self.env.render()  # not ideal; better just use last observation if you store it
        raise AttributeError(
            "Couldn't infer internal state. "
            "Inspect env.unwrapped and implement get_state/set_state for this environment."
        )

    def set_state(self, state):
        u = self.env.unwrapped

        if hasattr(u, "state"):
            u.state = copy.deepcopy(state)
            return

        if hasattr(u, "maze_view"):
            mv = u.maze_view
            if hasattr(mv, "robot") and hasattr(mv.robot, "position"):
                mv.robot.position = copy.deepcopy(state)
                return
            if hasattr(mv, "robot_pos"):
                mv.robot_pos = copy.deepcopy(state)
                return

        raise AttributeError(
            "Couldn't set internal state. "
            "Inspect env.unwrapped and implement get_state/set_state for this environment."
        )

    def transition(self, s, a):
        """
        One-step dynamics model using the real environment:
            P(s,a) -> (s', r, terminated, truncated, info)
        Does not permanently modify the current episode state.
        """
        state_backup = self.get_state()
        try:
            self.set_state(s)
            obs_next, reward, terminated, truncated, info = self.env.step(a)
            # If you want 'next state' instead of 'next observation', pull from get_state()
            s_next = self.get_state()
            return s_next, reward, terminated, truncated, info
        finally:
            self.set_state(state_backup)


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
env = MDPTransitionWrapper(env)

# --- Initialize rendering window ---
plt.ion()
fig, ax = plt.subplots()

# --- Run loop with random actions ---
obs, info = env.reset()
done = False

while not done:
    # Example: use the transition function without disturbing the live episode
    s = env.get_state()
    a = env.action_space.sample()
    s_next, r, terminated, truncated, info = env.transition(s, a)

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
