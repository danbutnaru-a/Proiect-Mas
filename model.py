from collections import deque
import math
import mesa
import threading
import pandas as pd
from mesa.space import MultiGrid

from maze_generator import FLOOR, WALL, bfs_shortest_path, generate_prim_maze

DIRECTIONS: dict[str, tuple[int, int]] = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}

OPPOSITE: dict[str, str] = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}

class ThreadSafeDataCollector(mesa.DataCollector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()

    def collect(self, model):
        with self._lock:
            super().collect(model)

    def get_model_vars_dataframe(self):
        with self._lock:
            if not self.model_vars:
                return pd.DataFrame()
            min_len = min(len(v) for v in self.model_vars.values())
            safe_data = {k: v[:min_len] for k, v in self.model_vars.items()}
            return pd.DataFrame(safe_data)

class WallAgent(mesa.Agent):
    """Static impassable wall cell."""

    def __init__(self, model: mesa.Model):
        super().__init__(model)

class FloorAgent(mesa.Agent):
    """Static floor cell that tracks the current cell weight for visualization."""

    def __init__(self, model: mesa.Model):
        super().__init__(model)
        self.weight: float = 1.0

class ExitAgent(mesa.Agent):
    """Static exit marker cell."""

    def __init__(self, model: mesa.Model):
        super().__init__(model)


class MazeAgent(mesa.Agent):

    def __init__(self, model: "MazeModel"):
        super().__init__(model)
        self.weights: dict[tuple[int, int], dict[str, float]] = self._init_weights()
        self.visited_edges: set[tuple[tuple[int, int], str]] = set()
        self.last_dir: str | None = None
        self.wait_ticks: int = 0

        self.backtracking: bool = False
        self.known_exit: tuple[int, int] | None = None
        self.exit_path: deque[tuple[int, int]] = deque()
        self.exited: bool = False

    def _init_weights(self) -> dict[tuple[int, int], dict[str, float]]:
        """Initialize 4 directional weights per cell: 1.0 into floor, 0.0 into wall."""
        w, h = self.model.maze_grid.shape
        weights: dict[tuple[int, int], dict[str, float]] = {}

        for x in range(w):
            for y in range(h):
                cell_w: dict[str, float] = {}
                for d_name, (dx, dy) in DIRECTIONS.items():
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and self.model.maze_grid[nx, ny] == FLOOR:
                        cell_w[d_name] = 1.0
                    else:
                        cell_w[d_name] = 0.0
                weights[(x, y)] = cell_w
        return weights

    # --- Broadcast Receivers ---

    def receive_move_broadcast(self, pos: tuple[int, int], direction: str) -> None:
        """Slightly decrease weight of a direction already taken by another agent."""
        current = self.weights[pos][direction]
        if current > 0.0:
            # Keep explored paths > 0 so they remain traversable; only dead ends become 0.0
            self.weights[pos][direction] = max(
                self.model.min_explored_weight,
                current - self.model.weight_decay,
            )

    def receive_dead_end_broadcast(self, pos: tuple[int, int], direction: str) -> None:
        """Set weight leading into a confirmed dead end to 0.0."""
        self.weights[pos][direction] = 0.0

    def receive_exit_broadcast(self, exit_pos: tuple[int, int]) -> None:
        """Store discovered exit coordinates and compute path to exit."""
        if self.exited:
            return
        self.known_exit = exit_pos
        self.backtracking = False
        if self.pos is not None:
            path = bfs_shortest_path(self.model.maze_grid, self.pos, exit_pos)
            self.exit_path = deque(path)

    # --- Movement Helpers ---

    def _neighbor(self, pos: tuple[int, int], direction: str) -> tuple[int, int]:
        dx, dy = DIRECTIONS[direction]
        return (pos[0] + dx, pos[1] + dy)

    def _is_occupied(self, pos: tuple[int, int]) -> bool:
        """Return True if another active MazeAgent occupies pos (exit cell is never blocked)."""
        if pos == self.model.exit_pos:
            return False
        contents = self.model.grid.get_cell_list_contents([pos])
        return any(isinstance(a, MazeAgent) and a is not self and not a.exited for a in contents)

    def _move_to(self, next_pos: tuple[int, int]) -> None:
        self.wait_ticks = 0
        self.model.grid.move_agent(self, next_pos)
        if next_pos == self.model.exit_pos:
            self._handle_exit_reached()

    def _handle_exit_reached(self) -> None:
        self.exited = True
        self.model.grid.remove_agent(self)
        self.model.notify_agent_exited(self)

    # --- Core Step Logic ---

    def step(self) -> None:
        if self.exited or self.pos is None:
            return

        # Phase 1: Exit has been discovered -> converge to exit
        if self.known_exit is not None:
            self._step_toward_exit()
            return

        # Phase 2: Exploration / Dead-end backtracking
        pos = self.pos
        open_dirs = [d for d in DIRECTIONS if self.weights[pos][d] > 0.0]

        if not open_dirs:
            # Fully sealed cell (rare edge case if all peers pruned surrounding branches)
            return

        # Detect entering a dead end (only 1 open direction and we arrived here from it)
        if len(open_dirs) == 1 and self.last_dir is not None and open_dirs[0] == OPPOSITE[self.last_dir]:
            self.backtracking = True

        if self.backtracking:
            self._step_backtrack(pos, open_dirs)
        else:
            self._step_explore(pos, open_dirs)

    def _step_toward_exit(self) -> None:
        if not self.exit_path:
            path = bfs_shortest_path(self.model.maze_grid, self.pos, self.known_exit)
            self.exit_path = deque(path)
        if not self.exit_path:
            return

        next_pos = self.exit_path[0]
        if not self._is_occupied(next_pos):
            self.exit_path.popleft()
            self._move_to(next_pos)

    def _step_backtrack(self, pos: tuple[int, int], open_dirs: list[str]) -> None:
        # Pick the single retreat path (or highest-weighted retreat if multiple)
        back_dir = open_dirs[0] if len(open_dirs) == 1 else max(
            open_dirs, key=lambda d: self.weights[pos][d]
        )
        next_pos = self._neighbor(pos, back_dir)

        if self._is_occupied(next_pos):
            return  # Wait a tick for traffic to clear

        # Move back and seal the dead-end branch behind us
        self.last_dir = back_dir
        self._move_to(next_pos)
        if self.exited:
            return

        dead_dir_from_next = OPPOSITE[back_dir]
        self.weights[next_pos][dead_dir_from_next] = 0.0
        self.weights[pos][back_dir] = 0.0

        # Inform other agents of the dead-end pruning
        self.model.broadcast_dead_end(self, next_pos, dead_dir_from_next)
        self.model.broadcast_dead_end(self, pos, back_dir)

        # Stop backtracking once we reach a junction with multiple open directions
        remaining_open = [d for d in DIRECTIONS if self.weights[next_pos][d] > 0.0]
        if len(remaining_open) > 1:
            self.backtracking = False

    def _step_explore(self, pos: tuple[int, int], open_dirs: list[str]) -> None:
        # 1. Rank all open directions by weight
        max_w = max(self.weights[pos][d] for d in open_dirs)
        best_dirs = [d for d in open_dirs if math.isclose(self.weights[pos][d], max_w, abs_tol=1e-9)]

        # 2. Check unoccupied directions among the best
        available_best = [d for d in best_dirs if not self._is_occupied(self._neighbor(pos, d))]

        if available_best:
            candidates = available_best
        else:
            blocked_by_backtracker = any(
                isinstance(a, MazeAgent) and a is not self and not a.exited and a.backtracking
                for d in best_dirs
                for a in self.model.grid.get_cell_list_contents([self._neighbor(pos, d)])
            )
            # Wait 1 tick for a normal peer; yield immediately to a backtracker or if still stuck
            if not blocked_by_backtracker and self.wait_ticks < 1:
                self.wait_ticks += 1
                return

            unoccupied_other = [d for d in open_dirs if not self._is_occupied(self._neighbor(pos, d))]
            if not unoccupied_other:
                self.wait_ticks += 1
                return

            alt_max_w = max(self.weights[pos][d] for d in unoccupied_other)
            candidates = [
                d for d in unoccupied_other
                if math.isclose(self.weights[pos][d], alt_max_w, abs_tol=1e-9)
            ]

        # 3. Tie-breaker: prefer directions not travelled by this agent (avoid turning back)
        reverse_dir = OPPOSITE[self.last_dir] if self.last_dir else None
        untravelled = [
            d for d in candidates
            if (pos, d) not in self.visited_edges and d != reverse_dir
        ]
        if untravelled:
            chosen_dir = self.random.choice(untravelled)
        else:
            not_turning_back = [d for d in candidates if d != reverse_dir]
            chosen_dir = self.random.choice(not_turning_back or candidates)

        next_pos = self._neighbor(pos, chosen_dir)
        self.visited_edges.add((pos, chosen_dir))
        self.last_dir = chosen_dir

        # 4. Decay both outgoing and return edges for all agents (including self)
        self.model.broadcast_move(self, pos, chosen_dir)
        self.model.broadcast_move(self, next_pos, OPPOSITE[chosen_dir])

        self._move_to(next_pos)


class MazeModel(mesa.Model):
    """Multi-agent maze-solving simulation model."""

    def __init__(
        self,
        width: int = 21,
        height: int = 21,
        num_agents: int = 4,
        weight_decay: float = 0.15,
        min_explored_weight: float = 0.05,
        seed: int | None = 42,
    ):
        super().__init__(seed=seed)
        self.num_agents = int(num_agents)
        self.weight_decay = float(weight_decay)
        self.min_explored_weight = float(min_explored_weight)

        # Generate maze using Randomized Prim's algorithm
        self.maze_grid, self.start_pos, self.exit_pos = generate_prim_maze(
            int(width), int(height), seed=seed
        )
        self.width, self.height = self.maze_grid.shape
        self.grid = MultiGrid(self.width, self.height, torus=False)

        self.exit_found: bool = False
        self.first_exit_step: int | None = None
        self.all_exited_step: int | None = None
        self.explored_cells: set[tuple[int, int]] = set()
        

        # Place static walls, floors, and exit
        for x in range(self.width):
            for y in range(self.height):
                if self.maze_grid[x, y] == WALL:
                    wall = WallAgent(self)
                    self.grid.place_agent(wall, (x, y))
                else:
                    floor = FloorAgent(self)
                    self.grid.place_agent(floor, (x, y))

        exit_marker = ExitAgent(self)
        self.grid.place_agent(exit_marker, self.exit_pos)

        # Spawn agents on distinct floor cells nearest to the start position
        spawn_positions = self._get_spawn_positions(self.num_agents)
        for pos in spawn_positions:
            agent = MazeAgent(self)
            self.grid.place_agent(agent, pos)
            self.explored_cells.add(pos)

        self.datacollector = ThreadSafeDataCollector(
            model_reporters={
                "Active Agents": lambda m: sum(
                    1 for a in m.agents_by_type.get(MazeAgent, []) if not a.exited
                ),
                "Exited Agents": lambda m: sum(
                    1 for a in m.agents_by_type.get(MazeAgent, []) if a.exited
                ),
                "Explored Floor (%)": lambda m: 100.0
                * len(m.explored_cells)
                / max(1, int((m.maze_grid == FLOOR).sum())),
            }
        )
        self.datacollector.collect(self)

    def _get_spawn_positions(self, count: int) -> list[tuple[int, int]]:
        """BFS outward from start_pos to give each agent a distinct starting floor cell."""
        w, h = self.maze_grid.shape
        visited = {self.start_pos}
        queue = deque([self.start_pos])
        positions: list[tuple[int, int]] = []

        while queue and len(positions) < count:
            pos = queue.popleft()
            if pos != self.exit_pos:
                positions.append(pos)
            x, y = pos
            for dx, dy in DIRECTIONS.values():
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and self.maze_grid[nx, ny] == FLOOR and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))

        return positions

    # --- Communication Hub ---

    def broadcast_move(self, sender: MazeAgent, pos: tuple[int, int], direction: str) -> None:
        for agent in self.agents_by_type.get(MazeAgent, []):
            if not agent.exited:
                agent.receive_move_broadcast(pos, direction)

    def broadcast_dead_end(self, sender: MazeAgent, pos: tuple[int, int], direction: str) -> None:
        for agent in self.agents_by_type.get(MazeAgent, []):
            if agent is not sender and not agent.exited:
                agent.receive_dead_end_broadcast(pos, direction)

    def notify_agent_exited(self, finder: MazeAgent) -> None:
        if not self.exit_found:
            self.exit_found = True
            self.first_exit_step = self.steps
            for agent in self.agents_by_type.get(MazeAgent, []):
                if agent is not finder and not agent.exited:
                    agent.receive_exit_broadcast(self.exit_pos)

        remaining = [a for a in self.agents_by_type.get(MazeAgent, []) if not a.exited]
        if not remaining:
            self.all_exited_step = self.steps
            self.running = False

    def _update_floor_weights(self) -> None:
        active_agents = [a for a in self.agents_by_type.get(MazeAgent, []) if not a.exited]
        if not active_agents:
            return

        # Use the first active agent's map (all agents stay synced via broadcasts)
        ref_weights = active_agents[0].weights
        for floor in self.agents_by_type.get(FloorAgent, []):
            floor.weight = max(ref_weights[floor.pos].values())

    def step(self) -> None:
        if not self.running:
            return

        # Shuffle execution order each step to avoid directional bias
        self.agents_by_type[MazeAgent].shuffle_do("step")

        for agent in self.agents_by_type.get(MazeAgent, []):
            if not agent.exited and agent.pos is not None:
                self.explored_cells.add(agent.pos)

        
        self._update_floor_weights()
        self.datacollector.collect(self)