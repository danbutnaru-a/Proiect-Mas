from collections import deque
import random
import numpy as np

# Grid cell types
WALL = 0
FLOOR = 1


def generate_prim_maze(width: int, height: int, seed: int | None = None) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """
    Generate a perfect maze using Randomized Prim's algorithm.

    Returns:
        grid: 2D numpy array of shape (width, height) where 1 = FLOOR, 0 = WALL.
        start: (x, y) entrance coordinate.
        exit_pos: (x, y) exit coordinate (farthest cell from start via BFS).
    """
    rng = random.Random(seed)

    # Ensure odd dimensions for clean wall/passage structure
    w = width if width % 2 == 1 else width + 1
    h = height if height % 2 == 1 else height + 1

    grid = np.zeros((w, h), dtype=int)
    start = (1, 1)
    grid[start] = FLOOR

    # Frontier holds candidate wall cells that could connect a passage to an unvisited cell
    def get_frontier_cells(cx: int, cy: int):
        cells = []
        for dx, dy in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            nx, ny = cx + dx, cy + dy
            if 1 <= nx < w - 1 and 1 <= ny < h - 1 and grid[nx, ny] == WALL:
                cells.append((nx, ny, cx + dx // 2, cy + dy // 2))
        return cells

    frontier = get_frontier_cells(*start)

    while frontier:
        idx = rng.randrange(len(frontier))
        nx, ny, wx, wy = frontier.pop(idx)

        if grid[nx, ny] == WALL:
            grid[wx, wy] = FLOOR
            grid[nx, ny] = FLOOR
            frontier.extend(get_frontier_cells(nx, ny))

    # Place the exit at the floor cell farthest from the start (maximizes exploration challenge)
    exit_pos = _find_farthest_cell(grid, start)
    return grid, start, exit_pos


def _find_farthest_cell(grid: np.ndarray, start: tuple[int, int]) -> tuple[int, int]:
    w, h = grid.shape
    visited = {start}
    queue = deque([(start, 0)])
    farthest = start

    while queue:
        (x, y), dist = queue.popleft()
        farthest = (x, y)
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[nx, ny] == FLOOR and (nx, ny) not in visited:
                visited.add((nx, ny))
                queue.append(((nx, ny), dist + 1))

    return farthest


def bfs_shortest_path(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Compute shortest path of floor cells from start to goal (excluding start)."""
    if start == goal:
        return []

    w, h = grid.shape
    visited = {start}
    queue = deque([(start, [])])

    while queue:
        (x, y), path = queue.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[nx, ny] == FLOOR and (nx, ny) not in visited:
                new_path = path + [(nx, ny)]
                if (nx, ny) == goal:
                    return new_path
                visited.add((nx, ny))
                queue.append(((nx, ny), new_path))

    return []