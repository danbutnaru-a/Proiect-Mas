from mesa.visualization import (
    Slider,
    SolaraViz,
    make_plot_component,
    make_space_component,
)

from model import ExitAgent, MazeAgent, MazeModel, WallAgent, FloorAgent

PURPLE_GRADIENT = [
    "#ffffff",  # 0.0 (dead end / 0 weight)
    "#f5ebff",
    "#ebd6ff",
    "#dfc0ff",
    "#d2a6ff",
    "#c48bff",
    "#b56eff",
    "#a54eff",
    "#942bff",
    "#7e00ff",  # 1.0 (unexplored / bright purple)
]

def weight_to_color(weight: float) -> str:
    clamped = max(0.0, min(1.0, weight))
    idx = min(len(PURPLE_GRADIENT) - 1, int(round(clamped * (len(PURPLE_GRADIENT) - 1))))
    return PURPLE_GRADIENT[idx]

def agent_portrayal(agent):
    if isinstance(agent, FloorAgent):
        return {
            "color": weight_to_color(agent.weight),
            "marker": "s",
            "size": 120,
            "zorder": 0,
        }

    if isinstance(agent, WallAgent):
        return {"color": "#222222", "marker": "s", "size": 120, "zorder": 1}

    if isinstance(agent, ExitAgent):
        return {"color": "#16a34a", "marker": "*", "size": 220, "zorder": 2}

    if isinstance(agent, MazeAgent):
        if agent.known_exit is not None:
            # Changed to gold/yellow so converging agents stand out against purple cells
            return {"color": "#eab308", "marker": "D", "size": 90, "zorder": 4}
        if agent.backtracking:
            return {"color": "#f97316", "marker": "^", "size": 90, "zorder": 4}
        return {"color": "#e81313", "marker": "o", "size": 90, "zorder": 4}

    return {}


def post_process_space(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Multi-Agent Maze Exploration (Blue=Explore, Orange=Backtrack, Purple=Exit)")


model_params = {
    "width": Slider("Maze Width (odd)", value=21, min=11, max=41, step=2),
    "height": Slider("Maze Height (odd)", value=21, min=11, max=41, step=2),
    "num_agents": Slider("Number of Agents", value=4, min=1, max=16, step=1),
    "weight_decay": Slider("Broadcast Weight Decay", value=0.15, min=0.05, max=0.50, step=0.05),
    "seed": Slider("Maze Seed", value=42, min=1, max=100, step=1),
}

# SolaraViz requires keyword arguments for model instantiation
initial_model = MazeModel(
    width=21,
    height=21,
    num_agents=4,
    weight_decay=0.15,
    seed=42,
)

space_component = make_space_component(
    agent_portrayal=agent_portrayal,
    post_process=post_process_space,
    draw_grid=False,
)

agents_chart = make_plot_component(["Active Agents", "Exited Agents"])
explored_chart = make_plot_component(["Explored Floor (%)"])

page = SolaraViz(
    model=initial_model,
    components=[space_component, agents_chart, explored_chart],
    model_params=model_params,
    name="Multi-Agent Maze Solver",
)