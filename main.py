import heapq
import argparse

EXAMPLES = {
    "4x4": [
        "R.D.",
        ".#.#",
        "D#..",
        "..D."
    ],
    "5x5": [
        "R...D",
        ".###.",
        ".D..#",
        ".#..D",
        "....."
    ]
}

DIRS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

class VacuumWorld:
    def __init__(self, lines):
        self.lines = lines
        self.rows = len(lines)
        self.cols = len(lines[0])

        self.obstacles = set()
        self.start = None
        dirt = set()

        for r in range(self.rows):
            for c in range(self.cols):
                ch = lines[r][c]
                if ch == "#":
                    self.obstacles.add((r, c))
                elif ch == "R":
                    self.start = (r, c)
                elif ch == "D":
                    dirt.add((r, c))

        self.initial_dirt = frozenset(dirt)

    def initial_state(self):
        return (self.start, self.initial_dirt)

    def goal_test(self, state):
        _, dirt = state
        return len(dirt) == 0

    def in_bounds(self, pos):
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def passable(self, pos):
        return pos not in self.obstacles

    def actions(self, state):
        (r, c), dirt = state
        acts = []

        for action, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            np = (nr, nc)
            if self.in_bounds(np) and self.passable(np):
                acts.append(action)

        if (r, c) in dirt:
            acts.append("CLEAN")

        return acts

    def result(self, state, action):
        (r, c), dirt = state

        if action == "CLEAN":
            new_dirt = set(dirt)
            new_dirt.remove((r, c))
            return ((r, c), frozenset(new_dirt))

        dr, dc = DIRS[action]
        new_pos = (r + dr, c + dc)
        return (new_pos, dirt)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def heuristic(state):
    pos, dirt = state
    if not dirt:
        return 0
    return min(manhattan(pos, d) for d in dirt)


def dfs_search(problem):
    start = problem.initial_state()
    stack = [(start, [])]
    explored = set()

    nodes_expanded = 0
    max_frontier = 1

    while stack:
        state, path = stack.pop()

        if problem.goal_test(state):
            return path, nodes_expanded, max_frontier

        if state in explored:
            continue

        explored.add(state)
        nodes_expanded += 1

        for act in problem.actions(state):
            child = problem.result(state, act)
            if child not in explored:
                stack.append((child, path + [act]))

        max_frontier = max(max_frontier, len(stack))

    return None, nodes_expanded, max_frontier


def astar_search(problem):
    start = problem.initial_state()

    heap = []
    heapq.heappush(heap, (heuristic(start), 0, start, []))

    best_g = {start: 0}

    nodes_expanded = 0
    max_frontier = 1

    while heap:
        f, g, state, path = heapq.heappop(heap)

        if problem.goal_test(state):
            return path, nodes_expanded, max_frontier

        if best_g.get(state, 999999) < g:
            continue

        nodes_expanded += 1

        for act in problem.actions(state):
            child = problem.result(state, act)
            new_g = g + 1
            if new_g < best_g.get(child, 999999):
                best_g[child] = new_g
                heapq.heappush(heap, (new_g + heuristic(child), new_g, child, path + [act]))

        max_frontier = max(max_frontier, len(heap))

    return None, nodes_expanded, max_frontier


FOUND = object()

def idastar_search(problem):
    start = problem.initial_state()
    threshold = heuristic(start)

    nodes_expanded_total = 0
    iterations = 0

    def dfs_bounded(state, g, bound, path, visited):
        nonlocal nodes_expanded_total

        f = g + heuristic(state)
        if f > bound:
            return f

        if problem.goal_test(state):
            return FOUND

        nodes_expanded_total += 1
        minimum = 999999

        for act in problem.actions(state):
            child = problem.result(state, act)
            if child in visited:
                continue

            visited.add(child)
            path.append(act)

            temp = dfs_bounded(child, g + 1, bound, path, visited)

            if temp is FOUND:
                return FOUND

            minimum = min(minimum, temp)

            path.pop()
            visited.remove(child)

        return minimum

    while True:
        iterations += 1
        path = []
        visited = {start}

        temp = dfs_bounded(start, 0, threshold, path, visited)

        if temp is FOUND:
            return path, nodes_expanded_total, iterations

        if temp == 999999:
            return None, nodes_expanded_total, iterations

        threshold = temp


def print_grid(lines):
    for row in lines:
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dfs", "astar", "idastar"], default="astar")
    parser.add_argument("--example", choices=list(EXAMPLES.keys()), default="4x4")
    args = parser.parse_args()

    lines = EXAMPLES[args.example]
    problem = VacuumWorld(lines)

    print("Grid:")
    print_grid(lines)
    print()

    if args.algo == "dfs":
        path, expanded, max_frontier = dfs_search(problem)
        print("Algorithm: DFS")
        print("Solution cost:", len(path) if path else None)
        print("Nodes expanded:", expanded)
        print("Max frontier size:", max_frontier)
        print("Path:", path)

    elif args.algo == "astar":
        path, expanded, max_frontier = astar_search(problem)
        print("Algorithm: A*")
        print("Solution cost:", len(path) if path else None)
        print("Nodes expanded:", expanded)
        print("Max frontier size:", max_frontier)
        print("Path:", path)

    else:
        path, expanded, iterations = idastar_search(problem)
        print("Algorithm: IDA*")
        print("Solution cost:", len(path) if path else None)
        print("Nodes expanded:", expanded)
        print("Iterations:", iterations)
        print("Path:", path)


if __name__ == "__main__":
    main()